//! Code generation with the same failure policy as lowering: a function the back end rejects (an op without a stencil
//! that slipped through, a value that does not fit its instruction field) is turned into a trap stub in place and the
//! module is generated again. A function that calls a libSystem symbol that does not exist (dyld would refuse to load
//! the executable) is stubbed the same way, and the import is bound to `abort` instead. Every such stub is reported.

use concorde_codegen::cpu::{CompileError, CpuBackend};
use concorde_codegen::ir::{ModuleBuf, Op};
use concorde_codegen::opcodes::{OP_CALLEXT, OP_GLOBALADDR, OP_PROLOGUE, OP_TRAP, TY_I8};
use concorde_lower::Stats;
use concorde_ty::dump::DefPaths;
use std::ffi::CString;

fn cg_gpu_enabled(has_gpu: bool, build_script: bool, env: Option<&str>) -> bool {
    if !has_gpu {
        return false;
    }
    match env {
        Some("cpu") => false,
        Some("gpu") => true,
        _ => !build_script,
    }
}

/// Whether code generation runs on the GPU: on by default whenever a Metal GPU is active (`Capabilities::has_gpu`),
/// unless `CONCORDE_CG=cpu` selects the CPU twin.
pub fn on_gpu() -> bool {
    on_gpu_for(false)
}

/// Whether code generation runs on the GPU for a build: on by default for normal builds (hello, crates, PM hosts,
/// final binaries) and off by default for unpinned Cargo `build_script_build` runs (releasing the cross-process GPU
/// lock after `front` while explicit `CONCORDE_CG=gpu|cpu` still overrides).
pub fn on_gpu_for(build_script: bool) -> bool {
    let env = std::env::var("CONCORDE_CG").ok();
    cg_gpu_enabled(concorde_cpu::Capabilities::global().has_gpu(), build_script, env.as_deref())
}

/// Code generation runs before giving up (every run stubs all the functions the previous one rejected).
const MAX_RUNS: usize = 4;

pub struct Rejected {
    pub func: usize,
    pub reason: String,
}

/// The function that contains op `n` (its ops run from a `Prologue`, the nearest at or before `n`, to the next one), and
/// the end of that run. Among functions that start at the same op, the highest id.
fn func_of(m: &ModuleBuf, n: u32) -> (usize, usize) {
    let ops = m.ops();
    let n = (n as usize).min(ops.len().saturating_sub(1));
    let first = (0..=n).rev().find(|&i| ops[i].code == OP_PROLOGUE).unwrap_or(0);
    let end = (n + 1..ops.len()).find(|&i| ops[i].code == OP_PROLOGUE).unwrap_or(ops.len());
    let fo = &m.func_first_op.as_slice()[..m.n_funcs];
    let f = m.measured.as_deref().and_then(|ms| ms.id_at(first as u32)).map(|f| f as usize).or_else(|| {
        // Not listed by the merge: the base's functions and those made after it (a scan of the starts).
        fo.iter().enumerate().filter(|&(_, &o)| o as usize == first).map(|(f, _)| f).max()
    });
    (f.unwrap_or(0), end)
}

/// What code generation changed in a module that a later build of the same world takes as its lowering's base (the
/// macro host's, `pm/share.rs`): the ops of the functions it stubbed and the imports before some were bound to `abort`.
/// The later build decides those again for itself (its own native libraries, its own stubs and counts).
#[derive(Default)]
pub struct Undo {
    ops: Vec<(usize, Vec<Op>)>,
    imports: Option<Vec<String>>,
}

impl Undo {
    /// Gives `m` back as lowering left it (but what its merge measured of the stubbed functions: measured again).
    pub fn apply(self, m: &mut ModuleBuf) {
        for (first, ops) in self.ops.into_iter().rev() {
            m.ops.as_mut_slice()[first + 1..first + 1 + ops.len()].copy_from_slice(&ops);
        }
        if let Some(i) = self.imports {
            m.imports = i;
        }
        m.dylibs.clear();
        m.import_lib.clear();
        m.link_files.clear();
        m.strip_plan = None;
        m.native_fns.clear();
        m.func_order.clear();
    }
}

fn stub_in_place(m: &mut ModuleBuf, f: usize, end: usize, undo: &mut Option<&mut Undo>) {
    // Keep the prologue; every other op becomes a trap (each one a block of its own, so block ids stay valid).
    let first = m.func_first_op.as_slice()[f] as usize;
    if let Some(u) = undo.as_deref_mut() {
        u.ops.push((first, m.ops()[first + 1..end].to_vec()));
    }
    let trap = Op { code: OP_TRAP, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 };
    for op in &mut m.ops.as_mut_slice()[first + 1..end] {
        *op = trap;
    }
    m.replace_native_by_trap(f, first + 1..end);
    // What lowering's merge measured of it no longer holds (what lowering worked out the executable keeps does: a stub
    // refers to less).
    if let Some(ms) = m.measured.as_deref_mut() {
        ms.forget(first as u32);
    }
    if let Some(p) = m.strip_plan.as_deref_mut() {
        p.forget(first as u32);
    }
}

/// Cached handle to `/usr/lib/libSystem.B.dylib` (already loaded in every macOS process).
fn libsystem_handle() -> usize {
    static HANDLE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *HANDLE.get_or_init(|| {
        // SAFETY: libSystem is loaded in every process; RTLD_NOLOAD only returns a handle to it.
        unsafe { libc::dlopen(c"/usr/lib/libSystem.B.dylib".as_ptr(), libc::RTLD_NOLOAD | libc::RTLD_LAZY) as usize }
    })
}

macro_rules! libsystem_syms {
    ($($s:literal),* $(,)?) => {
        /// Core symbols guaranteed present in macOS `/usr/lib/libSystem.B.dylib` (post leading-`_` strip), skipping `dlsym`.
        fn is_known_libsystem(sym: &str) -> bool {
            matches!(sym, $($s)|*)
        }
        #[cfg(test)]
        const KNOWN_LIBSYSTEM: &[&str] = &[$($s),*];
    };
}

libsystem_syms!(
    "malloc", "free", "realloc", "calloc", "posix_memalign", "memcpy", "memmove", "memset", "memcmp", "memchr", "bcmp",
    "strlen", "strnlen", "strcmp", "strncmp", "abort", "_exit", "exit", "write", "read", "pread", "pwrite", "open",
    "close", "fstat", "stat", "lstat", "lseek", "fcntl", "ioctl", "dup", "dup2", "pipe", "poll", "mmap", "munmap",
    "mprotect", "madvise", "sysconf", "sysctl", "sysctlbyname", "getpid", "getuid", "geteuid", "getgid", "getegid",
    "getcwd", "getenv", "setenv", "unsetenv", "sigaction", "sigaltstack", "pthread_create", "pthread_join",
    "pthread_detach", "pthread_self", "pthread_mutex_init", "pthread_mutex_destroy", "pthread_mutex_lock",
    "pthread_mutex_trylock", "pthread_mutex_unlock", "pthread_mutexattr_init", "pthread_mutexattr_settype",
    "pthread_mutexattr_destroy", "pthread_cond_init", "pthread_cond_destroy", "pthread_cond_wait",
    "pthread_cond_timedwait", "pthread_cond_signal", "pthread_cond_broadcast", "pthread_rwlock_rdlock",
    "pthread_rwlock_wrlock", "pthread_rwlock_unlock", "pthread_rwlock_destroy", "pthread_key_create",
    "pthread_key_delete", "pthread_getspecific", "pthread_setspecific", "pthread_attr_init", "pthread_attr_destroy",
    "pthread_attr_setstacksize", "clock_gettime", "gettimeofday", "nanosleep", "sched_yield", "dlopen", "dlsym",
    "dlclose", "dladdr", "backtrace", "backtrace_symbols", "__error", "_tlv_bootstrap", "_Unwind_Resume",
    "_Unwind_RaiseException", "_Unwind_DeleteException", "_Unwind_GetIP", "_Unwind_SetIP", "_Unwind_GetGR",
    "_Unwind_SetGR", "_Unwind_GetRegionStart", "_Unwind_GetLanguageSpecificData", "_Unwind_GetIPInfo",
    "_Unwind_Backtrace", "mach_absolute_time", "mach_timebase_info", "os_unfair_lock_lock", "os_unfair_lock_unlock",
    "os_unfair_lock_trylock", "arc4random_buf", "getentropy",
);

fn is_missing_sym(h: usize, name: &str) -> bool {
    let sym = name.strip_prefix('_').unwrap_or(name);
    if is_known_libsystem(sym) {
        return false;
    }
    if h == 0 {
        return false;
    }
    let bytes = sym.as_bytes();
    if bytes.contains(&0) {
        return true;
    }
    if bytes.len() < 256 {
        let mut buf = [0u8; 256];
        buf[..bytes.len()].copy_from_slice(bytes);
        // SAFETY: `h` is a loaded libSystem handle and `buf` is NUL-terminated.
        unsafe { libc::dlsym(h as *mut libc::c_void, buf.as_ptr() as *const libc::c_char) }.is_null()
    } else {
        let Ok(c) = CString::new(bytes) else { return true };
        // SAFETY: as above.
        unsafe { libc::dlsym(h as *mut libc::c_void, c.as_ptr()) }.is_null()
    }
}

/// Imports libSystem (with what it re-exports) does not define, of `names` (lowering asks this beside its merge:
/// `Opts::import_check`). Runs inline for small lists (`<= 64`) and on `concorde_cpu::shared_pool()` for larger
/// lists with zero fresh OS thread spawns and stack-buffered NUL-terminated `dlsym` lookups.
pub fn missing_of(names: &[String]) -> Vec<bool> {
    let h = libsystem_handle();
    if names.len() <= 64 {
        return names.iter().map(|n| is_missing_sym(h, n)).collect();
    }
    let out: Vec<std::sync::atomic::AtomicBool> =
        (0..names.len()).map(|_| std::sync::atomic::AtomicBool::new(false)).collect();
    let chunk = 32usize;
    let n_chunks = names.len().div_ceil(chunk);
    let workers = concorde_cpu::Capabilities::global().cpu_threads.clamp(1, 8);
    concorde_cpu::shared_pool().for_each_claimed(n_chunks, workers, |ci| {
        let lo = ci * chunk;
        let hi = (lo + chunk).min(names.len());
        for i in lo..hi {
            if is_missing_sym(h, &names[i]) {
                out[i].store(true, std::sync::atomic::Ordering::Relaxed);
            }
        }
    });
    out.into_iter().map(std::sync::atomic::AtomicBool::into_inner).collect()
}

/// Imports `x86_64-macos` `libSystem.B.tbd` does not define (uses `KNOWN_LIBSYSTEM` fast path + cached universal macOS
/// SDK `.tbd` exports; skips host ARM64 `dlopen`/`dlsym`).
pub fn missing_of_x86_darwin(names: &[String]) -> Vec<bool> {
    let mut tbd: Option<Option<&concorde_cpu::FxSet<String>>> = None;
    names
        .iter()
        .map(|name| {
            let sym = name.strip_prefix('_').unwrap_or(name);
            if is_known_libsystem(sym) {
                return false;
            }
            if name.as_bytes().contains(&0) {
                return true;
            }
            let set = *tbd.get_or_insert_with(|| crate::native::libsystem_tbd_exports(concorde_load::Arch::X86_64));
            match set {
                Some(s) => !s.contains(name),
                None => false,
            }
        })
        .collect()
}

/// Binds the imports libSystem lacks to the native library `libs` that exports them (`ModuleBuf::import_lib`), stubs
/// every function that calls one none of them has, and binds those to `abort`.
#[allow(clippy::too_many_arguments)]
pub fn check_imports(
    m: &mut ModuleBuf,
    target: concorde_load::TargetSpec,
    ls: &Stats,
    paths: &DefPaths,
    keep_going: bool,
    asked: Option<(std::thread::JoinHandle<Vec<bool>>, Vec<u32>, usize)>,
    libs: &crate::native::NativeLibs,
    mut undo: Option<&mut Undo>,
) -> Result<Vec<Rejected>, String> {
    let _span = concorde_cpu::trace::span("codegen: imports libSystem lacks");
    // The answer lowering asked for beside its merge, if the imports have not changed since; else everything is looked
    // up here.
    let miss = match asked.and_then(|(h, _calls, upto)| Some((h.join().ok()?, upto))) {
        Some((v, upto)) if v.len() == m.imports.len() && upto <= m.n_ops => v,
        _ => {
            if target.is_host() {
                missing_of(&m.imports)
            } else {
                missing_of_x86_darwin(&m.imports)
            }
        }
    };
    let mut miss = miss;
    if !libs.is_empty() {
        m.dylibs = libs.paths.clone();
        let miss_idx: Vec<usize> = miss.iter().enumerate().filter_map(|(i, &x)| x.then_some(i)).collect();
        if miss_idx.len() <= 64 {
            for i in miss_idx {
                if let Some(o) = libs.ordinal_of(&m.imports[i]) {
                    m.import_lib.insert(m.imports[i].clone(), o);
                    miss[i] = false;
                }
            }
        } else {
            let imports = &m.imports;
            let found: Vec<std::sync::atomic::AtomicU8> =
                (0..miss_idx.len()).map(|_| std::sync::atomic::AtomicU8::new(0)).collect();
            let chunk = 32usize;
            let n_chunks = miss_idx.len().div_ceil(chunk);
            let workers = concorde_cpu::Capabilities::global().cpu_threads.clamp(1, 8);
            concorde_cpu::shared_pool().for_each_claimed(n_chunks, workers, |ci| {
                let lo = ci * chunk;
                let hi = (lo + chunk).min(miss_idx.len());
                for j in lo..hi {
                    if let Some(o) = libs.ordinal_of(&imports[miss_idx[j]]) {
                        found[j].store(o, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            });
            for (j, i) in miss_idx.into_iter().enumerate() {
                let o = found[j].load(std::sync::atomic::Ordering::Relaxed);
                if o != 0 {
                    m.import_lib.insert(m.imports[i].clone(), o);
                    miss[i] = false;
                }
            }
        }
    }
    if !miss.iter().any(|&x| x) {
        return Ok(vec![]);
    }
    // Weak imports (`#[linkage = "extern_weak"]`) may be missing at runtime (`dyld_chained_import.weak_import = 1`
    // binds them to NULL): keep their real symbol names and never reject, stub, or rewrite them to `_abort`.
    if !m.weak_imports.is_empty() {
        for (i, is_miss) in miss.iter_mut().enumerate() {
            if *is_miss && m.weak_imports.iter().any(|w| w == &m.imports[i]) {
                *is_miss = false;
            }
        }
        if !miss.iter().any(|&x| x) {
            return Ok(vec![]);
        }
    }
    if let Some(u) = undo.as_deref_mut() {
        u.imports.get_or_insert_with(|| m.imports.clone());
    }
    let ops = m.ops();
    // (A `GlobalAddr` of an import, `sub` 2: an extern static. Scan all ops on this missing-import slow path so a
    // missing symbol referenced by both a dead `OP_CALLEXT` and a live `OP_GLOBALADDR` is never masked.)
    let bad = |op: &Op| {
        (op.code == OP_CALLEXT || (op.code == OP_GLOBALADDR && op.flags & 7 == 2))
            && miss.get(op.a as usize) == Some(&true)
    };
    let hits: Vec<u32> = ops.iter().enumerate().filter(|(_, op)| bad(op)).map(|(n, _)| n as u32).collect();
    let mut out = vec![];
    if !hits.is_empty() {
        let mut done = std::collections::HashSet::new();
        for &n in &hits {
            let (f, end) = func_of(m, n);
            if !done.insert(f) {
                continue;
            }
            let op = m.ops()[n as usize];
            let name = m.imports[op.a as usize].clone();
            let uses = if op.code == OP_CALLEXT { "calls" } else { "uses the static" };
            // (A function of the user crate that `main` does not reach is stubbed: rustc's linker strips it, and the
            // reference with it, `linking/executable-no-mangle-strip`.)
            if ls.user.get(f) == Some(&true) && ls.reachable.get(f) != Some(&false) && !keep_going {
                let also = if libs.is_empty() { String::new() } else { format!(" (nor {})", libs.paths.join(", ")) };
                return Err(format!("{} {uses} `{name}`, which libSystem does not define{also}", ls.name(f, paths)));
            }
            stub_in_place(m, f, end, &mut undo);
            out.push(Rejected { func: f, reason: format!("{uses} `{name}`, which libSystem does not define") });
        }
    }
    for (i, &x) in miss.iter().enumerate() {
        if x {
            m.imports[i] = "_abort".into();
        }
    }
    Ok(out)
}

/// The threads unlinking previous outputs (`compile`).
static UNLINKS: std::sync::Mutex<Vec<std::thread::JoinHandle<std::io::Result<()>>>> = std::sync::Mutex::new(Vec::new());

/// Waits for the previous outputs' unlinking before returning so no temporary `.old-*` file is left behind.
pub fn join_unlinks() {
    for h in std::mem::take(&mut *UNLINKS.lock().unwrap_or_else(|e| e.into_inner())) {
        let _ = h.join();
    }
}

/// Compiles `m` to `out` for `target`, stubbing rejected functions (user functions only when `keep_going`). Pushes the
/// wall ms of each back-end run to `runs`, and returns `(rejected, used_gpu)`.
#[allow(clippy::too_many_arguments)]
pub fn compile(
    m: &mut ModuleBuf,
    out: &str,
    target: concorde_load::TargetSpec,
    output_kind: crate::pipeline::OutputKind,
    static_pie: bool,
    strip_syms: bool,
    ls: &Stats,
    paths: &DefPaths,
    keep_going: bool,
    runs: &mut Vec<f64>,
    gpu: &mut concorde_gpu::MetalContext,
    mut undo: Option<&mut Undo>,
    use_gpu: bool,
) -> Result<(Vec<Rejected>, bool), String> {
    use crate::pipeline::OutputKind;
    #[derive(Clone, Copy)]
    enum Mode {
        Arm64MachO,
        Arm64Elf(concorde_codegen::elf::ElfConfig),
        X86MachO,
        X86Elf(concorde_codegen::elf::ElfConfig),
    }
    let elf_cfg = |mut c: concorde_codegen::elf::ElfConfig, allow_pie: bool| {
        c.strip_syms = strip_syms;
        if allow_pie {
            c.static_pie = static_pie;
        }
        c
    };
    let mode = match (target.arch, target.os, target.env) {
        (concorde_load::Arch::Aarch64, concorde_load::Os::MacOs, _) => Mode::Arm64MachO,
        (concorde_load::Arch::Aarch64, concorde_load::Os::Linux, concorde_load::Env::Gnu) => {
            Mode::Arm64Elf(elf_cfg(concorde_codegen::elf::ElfConfig::AARCH64_LINUX_GNU, true))
        }
        (concorde_load::Arch::Aarch64, concorde_load::Os::Linux, concorde_load::Env::Musl) => {
            Mode::Arm64Elf(elf_cfg(concorde_codegen::elf::ElfConfig::AARCH64_LINUX_MUSL, true))
        }
        (concorde_load::Arch::Aarch64, concorde_load::Os::Android, _) => {
            Mode::Arm64Elf(elf_cfg(concorde_codegen::elf::ElfConfig::AARCH64_LINUX_ANDROID, false))
        }
        (concorde_load::Arch::Aarch64, concorde_load::Os::None, _) => {
            Mode::Arm64Elf(elf_cfg(concorde_codegen::elf::ElfConfig::AARCH64_NONE, false))
        }
        (concorde_load::Arch::X86_64, concorde_load::Os::MacOs, _) => Mode::X86MachO,
        (concorde_load::Arch::X86_64, concorde_load::Os::Linux, concorde_load::Env::Gnu) => {
            Mode::X86Elf(elf_cfg(concorde_codegen::elf::ElfConfig::X86_64_LINUX_GNU, true))
        }
        (concorde_load::Arch::X86_64, concorde_load::Os::Linux, concorde_load::Env::Musl) => {
            Mode::X86Elf(elf_cfg(concorde_codegen::elf::ElfConfig::X86_64_LINUX_MUSL, true))
        }
        _ => return Err(format!("unsupported codegen target `{}`", target.triple)),
    };
    // A new file every time (the kernel caches code-signature state per vnode): an old one is renamed out of the way
    // and unlinked on a thread of its own, joined before the end (`join_unlinks`).
    let old = format!("{out}.old-{}", std::process::id());
    if std::fs::rename(out, &old).is_ok() {
        let h = std::thread::spawn(move || std::fs::remove_file(old));
        UNLINKS.lock().unwrap_or_else(|e| e.into_inner()).push(h);
    }
    // On the GPU first (`use_gpu`, Mach-O host executable): dead-stripped single command buffer, worst case checked
    // under the budget before commit. If a live op needs stubbing, native SSA functions are present, or the module
    // exceeds the budget, falls through seamlessly to the CPU twin (which links mixed native + stencil functions).
    if use_gpu
        && !m.has_native_fns()
        && m.func_order.is_empty()
        && matches!(mode, Mode::Arm64MachO)
        && output_kind == OutputKind::Bin
    {
        let t = std::time::Instant::now();
        let span = concorde_cpu::trace::span("codegen: back end run (GPU)");
        let r = concorde_codegen::compile::Backend::new(gpu, None)
            .and_then(|(be, _)| be.compile_stripped(gpu, m, out, true));
        drop(span);
        runs.push(t.elapsed().as_secs_f64() * 1e3);
        if r.is_ok() {
            return Ok((vec![], true));
        }
    }
    let mut rejected = vec![];
    // The functions nothing in the executable refers to are left out of it, as `ld -dead_strip` (every function is
    // still generated and checked).
    let be = CpuBackend::new().dead_strip(true);
    let has_native = m.has_native_fns() || !m.func_order.is_empty();
    let used_gpu = use_gpu
        && !has_native
        && (matches!(mode, Mode::X86MachO)
            || (matches!(mode, Mode::X86Elf(_)) && output_kind != OutputKind::Staticlib));
    // Each run reports every op it could not emit; all their functions are stubbed before the next run. Stubs always
    // compile, so a second run normally succeeds (a third covers a function pushed out of range by the first stubs).
    for _ in 0..MAX_RUNS {
        let _ = std::fs::remove_file(out);
        let t = std::time::Instant::now();
        let span = concorde_cpu::trace::span("codegen: back end run");
        let x86_gpu = (use_gpu && !has_native).then_some(&mut *gpu);
        let r = match (mode, output_kind) {
            (Mode::Arm64MachO, OutputKind::Bin) => be.compile_collect(m, out),
            (Mode::Arm64MachO, OutputKind::Cdylib) => {
                concorde_codegen::libout::compile_macho_arm64_cdylib_collect(m, out, true)
            }
            (Mode::Arm64MachO, OutputKind::Staticlib) => {
                concorde_codegen::libout::compile_macho_arm64_staticlib_collect(m, out, true)
            }
            (Mode::Arm64Elf(c), OutputKind::Bin) => concorde_codegen::elf::compile_collect(m, c, out),
            (Mode::X86Elf(c), OutputKind::Bin) => concorde_codegen::x86::compile_elf_collect(m, c, out, x86_gpu),
            (Mode::Arm64Elf(c) | Mode::X86Elf(c), OutputKind::Cdylib) => concorde_codegen::libout::compile_elf_cdylib_collect(
                m,
                c,
                out,
                if matches!(mode, Mode::X86Elf(_)) { x86_gpu } else { None },
            ),
            (Mode::Arm64Elf(c) | Mode::X86Elf(c), OutputKind::Staticlib) => {
                concorde_codegen::libout::compile_elf_staticlib_collect(m, c, out)
            }
            (Mode::X86MachO, OutputKind::Bin) => concorde_codegen::x86::compile_macho_collect(m, out, true, strip_syms, x86_gpu),
            (Mode::X86MachO, OutputKind::Cdylib) => {
                concorde_codegen::libout::compile_macho_x86_cdylib_collect(m, out, true, x86_gpu)
            }
            (Mode::X86MachO, OutputKind::Staticlib) => {
                concorde_codegen::libout::compile_macho_x86_staticlib_collect(m, out, true, x86_gpu)
            }
        };
        drop(span);
        runs.push(t.elapsed().as_secs_f64() * 1e3);
        // Ops it could not emit in functions the executable leaves out do not need another run: their functions are
        // stubbed below like the others, which changes nothing in the executable already written.
        let (bad, written) = match r {
            Ok(tm) if tm.dead_rejects.is_empty() => return Ok((rejected, used_gpu)),
            Ok(tm) => (tm.dead_rejects, true),
            Err(CompileError::Other(e)) => return Err(e),
            Err(CompileError::Ops(v)) => (v, false),
        };
        let mut done = std::collections::HashSet::new();
        for &(n, why) in &bad {
            if n as usize >= m.n_ops {
                return Err(format!("codegen error at op {n}: {why}"));
            }
            let (f, end) = func_of(m, n);
            if !done.insert(f) {
                continue;
            }
            let name = ls.name(f, paths);
            if ls.user.get(f) == Some(&true) && ls.reachable.get(f) != Some(&false) && !keep_going && !written {
                let _ = std::fs::remove_file(out);
                return Err(format!("codegen error at op {n} ({:?}): {why} (in {name})", m.ops()[n as usize]));
            }
            let op = m.ops()[n as usize];
            stub_in_place(m, f, end, &mut undo);
            let at = format!("op code {} type {} variant {}", op.code, op.ty, op.flags & 7);
            rejected.push(Rejected { func: f, reason: format!("codegen: {why} ({at})") });
        }
        if written {
            return Ok((rejected, used_gpu));
        }
    }
    Err(format!("code generation still fails after {MAX_RUNS} runs ({} functions stubbed)", rejected.len()))
}

/// Compiles `m` directly into an executable Apple Silicon `MAP_JIT` [`concorde_codegen::jit::JitImage`] in RAM
/// (**0 bytes written to disk**).
pub fn compile_in_memory(
    m: &ModuleBuf,
    runs: &mut Vec<f64>,
) -> Result<concorde_codegen::jit::JitImage, String> {
    let t = std::time::Instant::now();
    let span = concorde_cpu::trace::span("codegen: in-memory MAP_JIT load");
    let jit = concorde_codegen::jit::JitImage::load(m, concorde_codegen::jit::JitConfig::default())?;
    drop(span);
    runs.push(t.elapsed().as_secs_f64() * 1e3);
    Ok(jit)
}

/// Compiles `m` to an incremental ARM64 Mach-O executable with a reserved executable code cave and returns its
/// [`concorde_codegen::patch::PatchMap`] for subsequent sub-millisecond delta patching. Falls back seamlessly to
/// [`compile`] if any op requires stubbing.
#[allow(clippy::too_many_arguments)]
pub fn compile_incremental_patch_map(
    m: &mut ModuleBuf,
    out: &str,
    target: concorde_load::TargetSpec,
    output_kind: crate::pipeline::OutputKind,
    static_pie: bool,
    strip_syms: bool,
    ls: &Stats,
    paths: &DefPaths,
    keep_going: bool,
    runs: &mut Vec<f64>,
    gpu: &mut concorde_gpu::MetalContext,
    undo: Option<&mut Undo>,
    use_gpu: bool,
) -> Result<(Vec<Rejected>, Option<concorde_codegen::patch::PatchMap>, bool), String> {
    if !m.has_native_fns()
        && m.func_order.is_empty()
        && target.is_host()
        && output_kind == crate::pipeline::OutputKind::Bin
    {
        let old = format!("{out}.old-{}", std::process::id());
        if std::fs::rename(out, &old).is_ok() {
            let h = std::thread::spawn(move || std::fs::remove_file(old));
            UNLINKS.lock().unwrap_or_else(|e| e.into_inner()).push(h);
        }
        let t = std::time::Instant::now();
        let span = concorde_cpu::trace::span("codegen: incremental compile_with_patch_map");
        let r = concorde_codegen::patch::compile_with_patch_map(
            m,
            std::path::Path::new(out),
            concorde_codegen::patch::IncrementalConfig::default(),
        );
        drop(span);
        if let Ok((pm, _tm)) = r {
            runs.push(t.elapsed().as_secs_f64() * 1e3);
            return Ok((vec![], Some(pm), false));
        }
    }
    let (rej, used_gpu) =
        compile(m, out, target, output_kind, static_pie, strip_syms, ls, paths, keep_going, runs, gpu, undo, use_gpu)?;
    // If `compile` succeeded after stubbing 1+ rejected ops in `m` (e.g. large multi-hundred-crate Bevy apps),
    // retry `compile_with_patch_map` once on the now-clean stubbed module so disk APFS patching stays enabled!
    if target.is_host() && output_kind == crate::pipeline::OutputKind::Bin && !rej.is_empty() {
        let old = format!("{out}.old-pm-{}", std::process::id());
        if std::fs::rename(out, &old).is_ok() {
            let h = std::thread::spawn(move || std::fs::remove_file(old));
            UNLINKS.lock().unwrap_or_else(|e| e.into_inner()).push(h);
        }
        let t = std::time::Instant::now();
        if let Ok((pm, _tm)) = concorde_codegen::patch::compile_with_patch_map(
            m,
            std::path::Path::new(out),
            concorde_codegen::patch::IncrementalConfig::default(),
        ) {
            runs.push(t.elapsed().as_secs_f64() * 1e3);
            return Ok((rej, Some(pm), false));
        }
    }
    Ok((rej, None, used_gpu))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codegen_gpu_defaults_on_and_honors_cpu_override() {
        assert!(cg_gpu_enabled(true, false, None));
        assert!(cg_gpu_enabled(true, false, Some("gpu")));
        assert!(!cg_gpu_enabled(true, false, Some("cpu")));
        // Unpinned Cargo build scripts release the GPU after `front` by default, while `CONCORDE_CG=gpu` overrides.
        assert!(!cg_gpu_enabled(true, true, None));
        assert!(cg_gpu_enabled(true, true, Some("gpu")));
        assert!(!cg_gpu_enabled(true, true, Some("cpu")));
        assert!(!cg_gpu_enabled(false, false, None));
        assert!(!cg_gpu_enabled(false, false, Some("gpu")));
        assert!(!cg_gpu_enabled(false, true, Some("gpu")));
    }

    #[test]
    fn missing_of_whitelist_and_parallel_pool_match_dlsym() {
        let h = libsystem_handle();
        assert_ne!(h, 0, "libSystem handle must be available on macOS");
        // Every whitelisted symbol must actually resolve non-null via raw `dlsym`.
        for &sym in KNOWN_LIBSYSTEM {
            assert!(is_known_libsystem(sym), "missing from is_known_libsystem: {sym}");
            let c = CString::new(sym).unwrap();
            // SAFETY: valid handle & NUL-terminated C string.
            let p = unsafe { libc::dlsym(h as *mut libc::c_void, c.as_ptr()) };
            assert!(!p.is_null(), "whitelisted symbol `{sym}` not found in libSystem.B.dylib");
        }
        // Small (inline) batch: known, unknown, >=256-byte long name, interior NUL.
        let long_missing = format!("_{}", "x".repeat(300));
        let small = vec![
            "_malloc".to_string(),
            "__Unwind_Resume".to_string(),
            "__concorde_nonexistent_sym_xyz".to_string(),
            long_missing.clone(),
            "bad\0sym".to_string(),
        ];
        assert_eq!(missing_of(&small), vec![false, false, true, true, true]);
        // Large (> 64) batch exercises `concorde_cpu::shared_pool().for_each_claimed`.
        let mut large: Vec<String> = KNOWN_LIBSYSTEM.iter().map(|s| format!("_{s}")).collect();
        large.push("__concorde_nonexistent_sym_par".to_string());
        large.push(long_missing);
        assert!(large.len() > 64);
        let res = missing_of(&large);
        assert_eq!(res.len(), large.len());
        assert!(res[..KNOWN_LIBSYSTEM.len()].iter().all(|&m| !m));
        assert!(res[KNOWN_LIBSYSTEM.len()]);
        assert!(res[KNOWN_LIBSYSTEM.len() + 1]);
        // `x86_64-apple-darwin` uses `KNOWN_LIBSYSTEM` + universal SDK `libSystem.B.tbd` (no host ARM64 `dlsym`).
        let x86_res = missing_of_x86_darwin(&[
            "_malloc".to_string(),
            "__Unwind_Resume".to_string(),
            "_stat$INODE64".to_string(),
            "__concorde_nonexistent_sym_xyz".to_string(),
            "bad\0sym".to_string(),
        ]);
        assert_eq!(x86_res, vec![false, false, false, true, true]);
    }

    #[test]
    fn check_imports_preserves_weak_imports_and_catches_live_globaladdr_with_dead_callext() {
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_codegen::opcodes::{OP_RET, TY_I8, TY_PTR};
        use concorde_gpu::MetalContext;

        let ctx = MetalContext::host_only();
        let target = concorde_load::TargetSpec::AARCH64_APPLE_DARWIN;
        let paths = DefPaths::default();
        let libs = crate::native::NativeLibs::default();

        // 1. Missing weak import (`#[linkage = "extern_weak"]`) is kept intact (not rejected, not rewritten to `_abort`).
        {
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 32, funcs: 1, blocks: 4 }).unwrap();
            let weak_imp = m.import("__concorde_missing_weak_sym");
            m.weaken_import(weak_imp);
            let f0 = m.declare_func();
            let mut fb = FuncBuilder::new(&mut m, f0, 0);
            let p = fb.slot(TY_PTR);
            fb.got_addr(p, weak_imp);
            fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
            fb.finish();
            let ls = Stats { user: vec![true], reachable: vec![true], ..Stats::default() };
            let rej = check_imports(&mut m, target, &ls, &paths, false, None, &libs, None).unwrap();
            assert!(rej.is_empty(), "weak missing import must not be rejected (got {} rejections)", rej.len());
            assert_eq!(m.imports[weak_imp.0 as usize], "__concorde_missing_weak_sym");
        }

        // 2. Missing strong symbol referenced by BOTH a dead `OP_CALLEXT` (in `asked.calls`) AND a live
        //    `OP_GLOBALADDR` (not in `asked.calls`) must still fail on the live static reference!
        {
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 64, funcs: 2, blocks: 8 }).unwrap();
            let imp = m.import("__concorde_missing_shared_sym");
            // Func 0 (dead user fn): `OP_CALLEXT` on `imp`.
            let f_dead = m.declare_func();
            let mut fb = FuncBuilder::new(&mut m, f_dead, 0);
            let call_op = fb.m.n_ops as u32;
            fb.call_ext(imp, &[], None);
            fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
            fb.finish();
            // Func 1 (live user fn): `OP_GLOBALADDR` (`got_addr`) on the exact same `imp`.
            let f_live = m.declare_func();
            let mut fb = FuncBuilder::new(&mut m, f_live, 0);
            let p = fb.slot(TY_PTR);
            fb.got_addr(p, imp);
            fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
            fb.finish();
            let upto = m.n_ops;
            let h = std::thread::spawn(|| vec![true]);
            let ls = Stats { user: vec![true, true], reachable: vec![false, true], ..Stats::default() };
            let err = match check_imports(&mut m, target, &ls, &paths, false, Some((h, vec![call_op], upto)), &libs, None) {
                Err(e) => e,
                Ok(_) => panic!("live OP_GLOBALADDR must fail even when dead OP_CALLEXT used the same missing import"),
            };
            assert!(err.contains("uses the static `__concorde_missing_shared_sym`"), "{err}");
        }
    }
}
