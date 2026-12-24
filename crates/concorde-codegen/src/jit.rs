//! Pure in-memory zero-disk-write ARM64 JIT loader, executor, and live hot-patcher (`--in-memory`).
//!
//! Compiles a [`ModuleBuf`] directly into Apple Silicon `MAP_JIT` executable memory with **0 bytes written to disk**:
//! - Allocates `MAP_JIT` (`PROT_READ | PROT_WRITE | PROT_EXEC`) text with a reserved in-memory code cave.
//! - Allocates an adjacent RW data region (within ARM64 `ADRP` / DWARF `sdata4` ±2 GiB reach) holding `.rodata`,
//!   `.got` (resolved via `dlopen`/`dlsym`), writable `.data`/`.bss` (with an immutable init snapshot reset before
//!   each run), DWARF `.eh_frame` + `.gcc_except_table` (registered live with Apple `libunwind`'s `__register_frame`
//!   when `m.personality.is_some()`), and per-thread Darwin TLV descriptors backed by a register-preserving ARM64
//!   `_tlv_get_addr` trampoline + `pthread_key_create`.
//! - Emits ARM64 machine code directly at live virtual addresses via [`CpuBackend`]'s stencil engine, flips
//!   `pthread_jit_write_protect_np(1)` + `sys_icache_invalidate`, and executes `main` directly in memory (or in a
//!   CoW `fork()` child via [`JitImage::run_isolated`]).
//! - Hot-patches modified functions live in RAM via [`JitImage::patch_fn`] / [`JitImage::patch_ir_fn`] (in-place or
//!   code-cave + 4-byte `b` trampoline) in `< 0.1 ms` with **0 disk writes**.

use std::ffi::{CString, c_char, c_int, c_void};
use std::mem::MaybeUninit;
use std::ptr;
use std::time::Instant;

use crate::cpu::emit::{EmitCtx, emit_op_id};
use crate::cpu::tables::Tables;
use crate::cpu::{CpuBackend, measure_op_at, named_block};
use crate::elf::{
    aarch64_cfi_for_prologue, build_dwarf_cies, fde_byte_len, patch_lsda_offsets, write_eh_frame_section,
    write_eh_frame_section_cfi,
};
use crate::ir::{FAR_CALL_WORDS, ModuleBuf, NativeReloc, Op, RelocTarget, with_far_call, with_short_branch};
use crate::macho::check_ids;
use crate::opcodes::*;
use crate::patch::{encode_arm64_b, measure_single_fn_bytes, sym_hash};
use crate::strip::Funcs;
use crate::unwind::push_lsda_bounded;

const ARM64_NOP: u32 = 0xD503_201F;
const PAGE16K: usize = 0x4000;

const PROT_READ: c_int = 0x01;
const PROT_WRITE: c_int = 0x02;
const PROT_EXEC: c_int = 0x04;
const MAP_PRIVATE: c_int = 0x0002;
const MAP_ANON: c_int = 0x1000;
#[cfg(target_os = "macos")]
const MAP_JIT: c_int = 0x0800;
const MAP_FAILED: *mut c_void = usize::MAX as *mut c_void;

const RTLD_LAZY: c_int = 0x1;
const RTLD_GLOBAL: c_int = 0x8;
#[cfg(target_os = "macos")]
const RTLD_DEFAULT: *mut c_void = (-2isize) as *mut c_void;
#[cfg(not(target_os = "macos"))]
const RTLD_DEFAULT: *mut c_void = ptr::null_mut();

#[cfg(target_os = "macos")]
type PthreadKey = usize;
#[cfg(not(target_os = "macos"))]
type PthreadKey = u32;

unsafe extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, offset: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> c_int;
    fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn fork() -> c_int;
    fn waitpid(pid: c_int, status: *mut c_int, options: c_int) -> c_int;
    fn _exit(status: c_int) -> !;
    fn fflush(stream: *mut c_void) -> c_int;
    fn malloc(size: usize) -> *mut c_void;
    fn free(ptr: *mut c_void);
    fn pthread_key_create(key: *mut PthreadKey, destructor: Option<unsafe extern "C" fn(*mut c_void)>) -> c_int;
    fn pthread_key_delete(key: PthreadKey) -> c_int;
    fn pthread_getspecific(key: PthreadKey) -> *mut c_void;
    fn pthread_setspecific(key: PthreadKey, value: *const c_void) -> c_int;
    #[cfg(target_os = "macos")]
    fn pthread_jit_write_protect_np(enabled: c_int);
    #[cfg(target_os = "macos")]
    fn sys_icache_invalidate(start: *mut c_void, len: usize);
    #[cfg(target_os = "macos")]
    fn __register_frame(fde: *const c_void);
    #[cfg(target_os = "macos")]
    fn __deregister_frame(fde: *const c_void);
    #[cfg(target_os = "macos")]
    fn _NSGetArgc() -> *mut c_int;
    #[cfg(target_os = "macos")]
    fn _NSGetArgv() -> *mut *mut *mut c_char;
}

#[cfg(target_os = "macos")]
struct DarwinArgsGuard {
    prev_argc: c_int,
    prev_argv: *mut *mut c_char,
}

#[cfg(target_os = "macos")]
impl DarwinArgsGuard {
    /// Temporarily binds macOS `_NSGetArgc()`/`_NSGetArgv()` to `(argc, argv)` so Rust `std::env::args()` inside
    /// a JIT-executed program sees the compiled program's arguments rather than the host compiler's CLI flags,
    /// restoring the host values automatically on drop.
    unsafe fn install(argc: c_int, argv: *mut *mut c_char) -> Self {
        // SAFETY: `_NSGetArgc` / `_NSGetArgv` return libdyld's process-global argc/argv slots.
        unsafe {
            let argc_slot = _NSGetArgc();
            let argv_slot = _NSGetArgv();
            let prev_argc = *argc_slot;
            let prev_argv = *argv_slot;
            *argc_slot = argc;
            *argv_slot = argv;
            Self { prev_argc, prev_argv }
        }
    }
}

#[cfg(target_os = "macos")]
impl Drop for DarwinArgsGuard {
    fn drop(&mut self) {
        // SAFETY: restores the saved host argc/argv pointers before our temporary `argv` storage drops.
        unsafe {
            *_NSGetArgc() = self.prev_argc;
            *_NSGetArgv() = self.prev_argv;
        }
    }
}

#[inline]
fn jit_write_protect(enable_exec: bool) {
    #[cfg(target_os = "macos")]
    // SAFETY: Apple Silicon W^X per-thread toggle for `MAP_JIT` pages.
    unsafe {
        pthread_jit_write_protect_np(c_int::from(enable_exec));
    }
    #[cfg(not(target_os = "macos"))]
    let _ = enable_exec;
}

#[inline]
fn icache_invalidate(ptr: *mut c_void, len: usize) {
    #[cfg(target_os = "macos")]
    // SAFETY: flushes instruction cache lines for freshly written ARM64 words in `MAP_JIT`.
    unsafe {
        sys_icache_invalidate(ptr, len);
    }
    #[cfg(not(target_os = "macos"))]
    let _ = (ptr, len);
}

#[inline]
fn align_up(v: usize, a: usize) -> usize {
    (v + a - 1) & !(a - 1)
}

/// Per-`JitImage` TLS template metadata pointed to by every 24-byte Darwin TLV descriptor (`desc.meta`).
/// Field 0 is `helper_fn` (`jit_tlv_get_addr as u64`) so the ARM64 trampoline loads it directly via `[x0, #8] -> [x16]`.
#[repr(C)]
struct JitTlvMeta {
    helper_fn: u64,
    key: PthreadKey,
    init_ptr: *const u8,
    init_len: usize,
    _init_buf: Vec<u8>,
}

/// 24-byte Darwin TLV descriptor layout expected by `OP_TLSADDR` (`sub = 0`):
/// `adrp x0, desc; add x0, x0, #lo; ldr x16, [x0]; blr x16` -> returns `&tlv_slot` in `x0`.
#[repr(C)]
struct JitTlvDesc {
    thunk_addr: u64,
    meta: *const JitTlvMeta,
    slot_off: u64,
}

unsafe extern "C" fn jit_tlv_destructor(ptr: *mut c_void) {
    if !ptr.is_null() {
        // SAFETY: allocated by `malloc` inside `jit_tlv_get_addr`.
        unsafe { free(ptr) };
    }
}

/// Real per-thread TLS resolver invoked by the register-preserving ARM64 trampoline in `MAP_JIT`.
/// Each thread lazily allocates its own zero/template-initialized TLS block freed automatically on thread exit.
unsafe extern "C" fn jit_tlv_get_addr(desc: *const JitTlvDesc) -> *mut u8 {
    // SAFETY: `desc` and `desc.meta` live for the entire lifetime of `JitImage`.
    unsafe {
        let d = &*desc;
        let meta = &*d.meta;
        let mut base = pthread_getspecific(meta.key) as *mut u8;
        if base.is_null() {
            let alloc_sz = meta.init_len.max(16);
            base = malloc(alloc_sz) as *mut u8;
            if base.is_null() {
                return ptr::null_mut();
            }
            if meta.init_len > 0 {
                ptr::copy_nonoverlapping(meta.init_ptr, base, meta.init_len);
            }
            let _ = pthread_setspecific(meta.key, base as *const c_void);
        }
        base.add(d.slot_off as usize)
    }
}

/// Build the 32-word (128-byte) ARM64 register-preserving `_tlv_get_addr` trampoline.
/// Saves `x1..x15, x18` and `q0..q7` around `jit_tlv_get_addr(x0)` so callers keep live values across `OP_TLSADDR`
/// (matching Apple's real Darwin `_tlv_get_addr` ABI where only `x0, x16, x17, x30` may be clobbered).
fn build_tlv_trampoline_words() -> [u32; 32] {
    let stp_g = |t1: u32, t2: u32, off: u32| 0xA900_03E0 | ((off / 8) << 15) | (t2 << 10) | t1;
    let ldp_g = |t1: u32, t2: u32, off: u32| 0xA940_03E0 | ((off / 8) << 15) | (t2 << 10) | t1;
    let stp_q = |t1: u32, t2: u32, off: u32| 0xAD00_03E0 | ((off / 16) << 15) | (t2 << 10) | t1;
    let ldp_q = |t1: u32, t2: u32, off: u32| 0xAD40_03E0 | ((off / 16) << 15) | (t2 << 10) | t1;
    [
        0xA9BF_7BFD, // stp x29, x30, [sp, #-16]!
        0x9100_03FD, // mov x29, sp
        0xD104_03FF, // sub sp, sp, #256
        stp_g(1, 2, 0),
        stp_g(3, 4, 16),
        stp_g(5, 6, 32),
        stp_g(7, 8, 48),
        stp_g(9, 10, 64),
        stp_g(11, 12, 80),
        stp_g(13, 14, 96),
        stp_g(15, 18, 112),
        stp_q(0, 1, 128),
        stp_q(2, 3, 160),
        stp_q(4, 5, 192),
        stp_q(6, 7, 224),
        0xF940_0410, // ldr x16, [x0, #8]   ; x16 = desc.meta
        0xF940_0210, // ldr x16, [x16, #0]  ; x16 = meta.helper_fn (jit_tlv_get_addr)
        0xD63F_0200, // blr x16             ; x0 = &thread_local_slot
        ldp_q(0, 1, 128),
        ldp_q(2, 3, 160),
        ldp_q(4, 5, 192),
        ldp_q(6, 7, 224),
        ldp_g(1, 2, 0),
        ldp_g(3, 4, 16),
        ldp_g(5, 6, 32),
        ldp_g(7, 8, 48),
        ldp_g(9, 10, 64),
        ldp_g(11, 12, 80),
        ldp_g(13, 14, 96),
        ldp_g(15, 18, 112),
        0x9104_03FF, // add sp, sp, #256
        0xA8C1_7BFD, // ldp x29, x30, [sp], #16  (followed by `ret` at word 32 — see 36-word slot below!)
    ]
}

const TLV_TRAMPOLINE_BYTES: usize = 144; // 36 words (32 above + `ret` + 3 `nop` padding)

/// Configuration for [`JitImage::load`].
#[derive(Clone, Copy, Debug)]
pub struct JitConfig {
    /// Bytes reserved inside `MAP_JIT` for hot-patched relocated functions (default: `64 KiB`).
    pub code_cave_bytes: usize,
    /// Dead-strip unreachable functions before emitting into RAM (default: `true`).
    pub dead_strip: bool,
    /// Register DWARF `.eh_frame` FDEs with `libunwind` when `m.personality.is_some()` (default: `true`).
    pub register_unwind: bool,
}

impl Default for JitConfig {
    fn default() -> Self {
        Self { code_cave_bytes: 64 * 1024, dead_strip: true, register_unwind: true }
    }
}

/// Per-function metadata inside a live [`JitImage`].
#[derive(Clone, Copy, Debug)]
pub struct JitFnEntry {
    pub sym_hash: u64,
    pub func_id: u32,
    /// Byte offset from `text_base` of the function's entry point.
    pub text_off: usize,
    /// Current machine code length in bytes.
    pub code_len: usize,
    /// Available in-place byte capacity before trampoline relocation into the code cave.
    pub slot_cap: usize,
}

/// Relocation kind for raw machine-word hot-patching via [`JitImage::patch_fn`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JitRelocKind {
    /// 26-bit PC-relative branch (`b` / `bl`) at `word_off`.
    Branch26,
    /// 2-instruction `adrp` + `add #pageoff` at `word_off` and `word_off + 1`.
    AdrpAdd,
    /// 2-instruction `adrp` + `ldr x?, [x?, #pageoff]` (8-byte scaled) at `word_off` and `word_off + 1`.
    AdrpLdr64,
}

/// One relocation applied by [`JitImage::patch_fn`] against the live target address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JitReloc {
    pub word_off: usize,
    pub kind: JitRelocKind,
    pub target_addr: u64,
}

/// Telemetry returned by [`JitImage::patch_fn`] and [`JitImage::patch_ir_fn`].
#[derive(Clone, Copy, Debug, Default)]
pub struct JitPatchReport {
    pub in_place: bool,
    pub bytes_written: usize,
    pub patch_ms: f64,
}

/// Telemetry recorded by [`JitImage::load`].
#[derive(Clone, Copy, Debug, Default)]
pub struct JitLoadStats {
    pub plan_ms: f64,
    pub emit_ms: f64,
    pub total_ms: f64,
    pub text_bytes: usize,
    pub cave_bytes: usize,
    pub data_bytes: usize,
    pub registered_fdes: usize,
}

/// A live in-memory ARM64 executable loaded directly into `MAP_JIT` RAM with 0 bytes written to disk.
pub struct JitImage {
    text_ptr: *mut u8,
    text_cap: usize,
    data_ptr: *mut u8,
    data_cap: usize,
    /// Byte offset of writable `.data` inside `data_ptr`.
    data_off: usize,
    /// Immutable initial `.data` bytes (copied into `data_ptr + data_off` on every `reset_data` / `run`).
    data_init: Vec<u8>,
    /// Heap-owned per-thread TLS metadata referenced by live TLV descriptors (when `!m.tlvs.is_empty()`).
    tlv_meta: Option<*mut JitTlvMeta>,
    /// Live FDE pointers registered via `__register_frame` (deregistered in reverse order on `Drop`).
    registered_fdes: Vec<*const c_void>,
    /// Virtual address of the entry function (`main`).
    entry_addr: u64,
    /// Current write cursor (byte offset from `text_ptr`) inside the in-memory code cave.
    cave_off: usize,
    /// Remaining bytes in the in-memory code cave.
    cave_cap: usize,
    /// Layout array for single-function re-emission via [`JitImage::patch_ir_fn`].
    layout: [u64; N_LAYOUT],
    /// Per-`FuncId` word offset from `text_ptr` (`u32::MAX` for dead functions).
    func_word_offs: Vec<u32>,
    /// Live patchable function table.
    fns: Vec<JitFnEntry>,
    /// Load timing & size telemetry.
    pub stats: JitLoadStats,
}

impl Drop for JitImage {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        for &fde in self.registered_fdes.iter().rev() {
            // SAFETY: registered by `__register_frame` in `JitImage::load`, still inside `data_ptr`.
            unsafe { __deregister_frame(fde) };
        }
        if let Some(meta_ptr) = self.tlv_meta.take() {
            // SAFETY: uniquely owned by `JitImage`, allocated via `Box::into_raw` in `load`.
            unsafe {
                let meta = Box::from_raw(meta_ptr);
                let cur = pthread_getspecific(meta.key);
                if !cur.is_null() {
                    let _ = pthread_setspecific(meta.key, ptr::null());
                    free(cur);
                }
                let _ = pthread_key_delete(meta.key);
            }
        }
        if !self.text_ptr.is_null() && self.text_cap > 0 {
            // SAFETY: allocated by `mmap` in `JitImage::load`.
            unsafe {
                munmap(self.text_ptr as *mut c_void, self.text_cap);
            }
        }
        if !self.data_ptr.is_null() && self.data_cap > 0 {
            // SAFETY: allocated by `mmap` in `JitImage::load`.
            unsafe {
                munmap(self.data_ptr as *mut c_void, self.data_cap);
            }
        }
    }
}

/// Resolve a Darwin symbol name (with leading `_`) via `RTLD_DEFAULT` and any `dlopen`ed extra dylibs.
fn resolve_darwin_sym(sym: &str, dylib_handles: &[*mut c_void]) -> Result<u64, String> {
    let raw = sym.strip_prefix('_').unwrap_or(sym);
    let cstr = CString::new(raw).map_err(|_| format!("invalid symbol name {sym:?}"))?;
    // SAFETY: valid NUL-terminated C string passed to `dlsym`.
    let p = unsafe { dlsym(RTLD_DEFAULT, cstr.as_ptr()) };
    if !p.is_null() {
        return Ok(p as u64);
    }
    for &h in dylib_handles {
        let p = unsafe { dlsym(h, cstr.as_ptr()) };
        if !p.is_null() {
            return Ok(p as u64);
        }
    }
    Err(format!("unresolved JIT import symbol `{sym}`"))
}

/// Allocate `MAP_JIT` executable text and an adjacent RW data region guaranteed within ARM64 `ADRP` / `sdata4` ±2 GiB.
fn alloc_jit_regions(text_cap: usize, data_cap: usize) -> Result<(*mut u8, *mut u8), String> {
    #[cfg(target_os = "macos")]
    let text_flags = MAP_PRIVATE | MAP_ANON | MAP_JIT;
    #[cfg(not(target_os = "macos"))]
    let text_flags = MAP_PRIVATE | MAP_ANON;

    // SAFETY: anonymous memory mapping of page-aligned size.
    let text = unsafe { mmap(ptr::null_mut(), text_cap, PROT_READ | PROT_WRITE | PROT_EXEC, text_flags, -1, 0) };
    if text == MAP_FAILED || text.is_null() {
        return Err(format!("mmap(MAP_JIT, {text_cap} B) failed: {}", std::io::Error::last_os_error()));
    }

    // Place RW data/rodata/GOT/eh_frame within ±1.5 GiB so ARM64 `ADRP` (±4 GiB) AND DWARF `sdata4` (±2 GiB) fit!
    let mut data = ptr::null_mut();
    let hints = [
        (text as usize).wrapping_add(text_cap),
        (text as usize).saturating_sub(data_cap),
        (text as usize).wrapping_add(text_cap + (16 << 20)),
        0,
    ];
    for hint in hints {
        // SAFETY: hint-only anonymous RW mapping (no MAP_FIXED).
        let p = unsafe { mmap(hint as *mut c_void, data_cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0) };
        if p == MAP_FAILED || p.is_null() {
            continue;
        }
        let dist = (p as u64).abs_diff(text as u64);
        if dist < (3u64 << 29) {
            data = p;
            break;
        }
        unsafe {
            munmap(p, data_cap);
        }
    }
    if data.is_null() {
        unsafe {
            munmap(text, text_cap);
        }
        return Err("failed to allocate RW data region within ±1.5 GiB of MAP_JIT text".into());
    }
    Ok((text as *mut u8, data as *mut u8))
}

impl JitImage {
    /// Compile and load `m` directly into Apple Silicon `MAP_JIT` RAM (**0 bytes written to disk!**).
    pub fn load(m: &ModuleBuf, cfg: JitConfig) -> Result<Self, String> {
        let t_all = Instant::now();
        check_ids(m)?;

        // Load any extra native dylibs declared by the module (libobjc, CoreFoundation, Security, etc.).
        let mut dylib_handles: Vec<*mut c_void> = Vec::with_capacity(m.dylibs.len());
        for lib in &m.dylibs {
            if let Ok(cpath) = CString::new(lib.as_str()) {
                // SAFETY: NUL-terminated path passed to `dlopen`.
                let h = unsafe { dlopen(cpath.as_ptr(), RTLD_LAZY | RTLD_GLOBAL) };
                if h.is_null() {
                    return Err(format!("dlopen({lib:?}) failed"));
                }
                dylib_handles.push(h);
            }
        }

        if m.has_native_fns() || !m.func_order.is_empty() {
            return Self::load_native(m, cfg, t_all, dylib_handles);
        }

        let t_plan = Instant::now();
        let be = CpuBackend::new().dead_strip(cfg.dead_strip);
        let owned_funcs = (cfg.dead_strip && m.strip_plan.is_none()).then(|| Funcs::reachable(m));
        let fr = if cfg.dead_strip { owned_funcs.as_ref().or(m.strip_plan.as_deref()) } else { None };
        let plan = be.plan_code(m, fr);
        let plan_ms = t_plan.elapsed().as_secs_f64() * 1e3;

        // Mark imports referenced by live code so dead/unused imports never block JIT loading.
        let ops = m.ops();
        let n_ops = ops.len();
        let blocks = &m.block_first_op.as_slice()[..m.n_blocks];
        let mut live_imp = vec![false; m.imports.len()];
        let mut mark_imports = |slice: &[Op]| {
            for op in slice {
                if (op.code == OP_CALLEXT || (op.code == OP_GLOBALADDR && (op.flags & 7) == 2))
                    && (op.a as usize) < live_imp.len()
                {
                    live_imp[op.a as usize] = true;
                }
            }
        };
        // Collect live functions in code order for DWARF `.eh_frame` + LSDA planning.
        let mut live_fns: Vec<(u32, u32, bool, Op, u32)> = Vec::new(); // (start_op, end_op, has_pads, prologue, lsda_off)
        if let Some(fs) = fr {
            let pre = fs.starts.first().map_or(n_ops, |&s| (s as usize).min(n_ops));
            mark_imports(&ops[..pre]);
            for r in 0..fs.starts.len() {
                if fs.live[r] {
                    let s = fs.starts[r];
                    let e = fs.end(r, n_ops);
                    mark_imports(&ops[s as usize..e as usize]);
                    live_fns.push((s, e, fs.pads[r], ops[s as usize], u32::MAX));
                }
            }
        } else {
            mark_imports(ops);
            let (starts, pads) = crate::unwind::functions(ops);
            for (r, &s) in starts.iter().enumerate() {
                let e = starts.get(r + 1).copied().unwrap_or(n_ops as u32);
                live_fns.push((s, e, pads[r], ops[s as usize], u32::MAX));
            }
        }

        // Plan DWARF `.eh_frame` + `.gcc_except_table` when unwinding personality is present.
        let want_unwind = cfg.register_unwind && m.personality.is_some() && !live_fns.is_empty();
        let mut lsda_bytes = Vec::new();
        let mut lsda_recs = Vec::new();
        let mut cie_bytes = Vec::new();
        let mut cie1_off = 0u32;
        let mut pers_field_off = 0u32;
        let mut fde_offs = Vec::new();
        let mut eh_frame_size = 0usize;
        if want_unwind {
            let mut sites = Vec::new();
            let n_live = live_fns.len();
            for idx in 0..n_live {
                if !live_fns[idx].2 {
                    continue;
                }
                let (s, e) = (live_fns[idx].0, live_fns[idx].1);
                let end_ref = live_fns.get(idx + 1).map_or(n_ops as u32, |next| next.0);
                live_fns[idx].4 = lsda_bytes.len() as u32;
                if let Some(bad) = push_lsda_bounded(
                    ops,
                    blocks,
                    s,
                    e,
                    end_ref,
                    plan.any_far_calls(),
                    0,
                    &mut sites,
                    &mut lsda_bytes,
                    &mut lsda_recs,
                ) {
                    return Err(format!("JIT unwind: op {bad} names nonexistent landing-pad block"));
                }
            }
            let (cb, c1, pf) = build_dwarf_cies(false, true);
            cie_bytes = cb;
            cie1_off = c1;
            pers_field_off = pf;
            eh_frame_size = cie_bytes.len();
            fde_offs.reserve(live_fns.len());
            for lf in &live_fns {
                fde_offs.push(eh_frame_size as u32);
                eh_frame_size += fde_byte_len(aarch64_cfi_for_prologue(lf.3), lf.4 != u32::MAX);
            }
            eh_frame_size += 4; // 0-length terminator
        }

        // Size text (`code + 144 B register-preserving TLV trampoline + reserved code cave`) and RW data
        // (`rodata | got | data | tvars | eh_frame | lsda`).
        let code_bytes = (plan.total_words as usize) * 4;
        let thunk_off = align_up(code_bytes, 16);
        let cave_start = thunk_off + TLV_TRAMPOLINE_BYTES;
        let cave_cap = align_up(cfg.code_cave_bytes.max(4096), 16);
        let text_cap = align_up(cave_start + cave_cap, PAGE16K);

        let ro_len = align_up(m.rodata.len().max(16), 16);
        let got_off = align_up(ro_len, 16);
        let got_len = align_up((m.imports.len() * 8).max(16), 16);
        let data_off = align_up(got_off + got_len, 16);
        let data_len = align_up(m.data.len().max(16), 16);
        let tvars_off = align_up(data_off + data_len, 16);
        let tvars_len = align_up(m.tlvs.len() * 24, 16);
        let eh_off = align_up(tvars_off + tvars_len, 16);
        let eh_len = align_up(eh_frame_size, 16);
        let lsda_off = align_up(eh_off + eh_len, 16);
        let lsda_len = align_up(lsda_bytes.len(), 16);
        let data_cap = align_up((lsda_off + lsda_len).max(PAGE16K), PAGE16K);

        let (text_ptr, data_ptr) = alloc_jit_regions(text_cap, data_cap)?;
        let text_vm = text_ptr as u64;
        let ro_vm = data_ptr as u64;
        let got_vm = data_ptr as u64 + got_off as u64;
        let data_vm = data_ptr as u64 + data_off as u64;
        let tvars_rel = (tvars_off - data_off) as u64;

        let mut layout = [0u64; N_LAYOUT];
        layout[LF_TEXT_OFF as usize] = 0;
        layout[LF_TEXT_WORDS as usize] = plan.total_words as u64;
        layout[LF_TEXT_VM as usize] = text_vm;
        layout[LF_RODATA_VM as usize] = ro_vm;
        layout[LF_GOT_VM as usize] = got_vm;
        layout[LF_DATA_VM as usize] = data_vm;
        layout[LF_TVARS_REL as usize] = tvars_rel;

        // Emit ARM64 code directly for the live virtual addresses.
        let t_emit = Instant::now();
        let mut code_words = vec![0u32; plan.total_words as usize];
        let mut kept_off: Vec<MaybeUninit<u32>> = Vec::new();
        if fr.is_some() {
            kept_off.reserve_exact(n_ops);
            // SAFETY: `MaybeUninit` requires no initialization.
            unsafe { kept_off.set_len(n_ops) };
        }
        let emit_res = be.emit_code_words(m, fr, &plan, &layout, &mut code_words, &mut kept_off);
        if let Err(e) = emit_res {
            unsafe {
                munmap(text_ptr as *mut c_void, text_cap);
                munmap(data_ptr as *mut c_void, data_cap);
            }
            return Err(e.message(m));
        }
        let dead_rejects = emit_res.unwrap();
        if !dead_rejects.is_empty() {
            unsafe {
                munmap(text_ptr as *mut c_void, text_cap);
                munmap(data_ptr as *mut c_void, data_cap);
            }
            return Err(crate::cpu::CompileError::Ops(dead_rejects).message(m));
        }

        // Write `.text`, 36-word register-preserving TLV trampoline, and `nop`-filled code cave into `MAP_JIT`.
        let tlv_thunk_addr = text_vm + thunk_off as u64;
        let tramp_body = build_tlv_trampoline_words();
        let mut tramp_full = [ARM64_NOP; 36];
        tramp_full[..32].copy_from_slice(&tramp_body);
        tramp_full[32] = 0xD65F_03C0; // ret
        jit_write_protect(false);
        // SAFETY: `text_ptr` is `MAP_JIT` with write access enabled and capacity `text_cap`.
        unsafe {
            if !code_words.is_empty() {
                ptr::copy_nonoverlapping(code_words.as_ptr() as *const u8, text_ptr, code_bytes);
            }
            ptr::copy_nonoverlapping(tramp_full.as_ptr() as *const u8, text_ptr.add(thunk_off), TLV_TRAMPOLINE_BYTES);
            let cave_words = std::slice::from_raw_parts_mut(text_ptr.add(cave_start) as *mut u32, cave_cap / 4);
            cave_words.fill(ARM64_NOP);
        }
        jit_write_protect(true);
        icache_invalidate(text_ptr as *mut c_void, cave_start + cave_cap);

        // Populate `.rodata`.
        if !m.rodata.is_empty() {
            // SAFETY: `m.rodata.len() <= ro_len <= data_cap`.
            unsafe {
                ptr::copy_nonoverlapping(m.rodata.as_ptr(), data_ptr, m.rodata.len());
            }
        }

        // Populate `.got` via `dlsym` (binding `__tlv_bootstrap` -> TLV trampoline, `___dso_handle` -> `text_vm`).
        for (i, sym) in m.imports.iter().enumerate() {
            let addr = if sym == "__tlv_bootstrap" || sym == "___tlv_bootstrap" {
                tlv_thunk_addr
            } else if sym == "___dso_handle" || sym == "__dso_handle" {
                text_vm
            } else if live_imp[i] {
                match resolve_darwin_sym(sym, &dylib_handles) {
                    Ok(a) => a,
                    Err(e) => {
                        unsafe {
                            munmap(text_ptr as *mut c_void, text_cap);
                            munmap(data_ptr as *mut c_void, data_cap);
                        }
                        return Err(e);
                    }
                }
            } else {
                0
            };
            // SAFETY: `got_off + 8 * i + 8 <= data_cap`.
            unsafe {
                ptr::write_unaligned(data_ptr.add(got_off + i * 8) as *mut u64, addr);
            }
        }

        // Build per-FuncId word offsets & live function table.
        let func_first = &m.func_first_op.as_slice()[..m.n_funcs];
        let mut func_word_offs = vec![u32::MAX; m.n_funcs];
        let mut fns = Vec::new();
        match (fr, &plan.placed) {
            (Some(fs), Some(p)) => {
                let nf = fs.starts.len();
                let mut live_ranks: Vec<usize> = (0..nf).filter(|&r| fs.live[r]).collect();
                live_ranks.sort_unstable_by_key(|&r| p.base[r]);
                let mut rank_len_words = vec![0u32; nf];
                for (k, &r) in live_ranks.iter().enumerate() {
                    let end_w = live_ranks.get(k + 1).map_or(plan.total_words, |&nr| p.base[nr]);
                    rank_len_words[r] = end_w.saturating_sub(p.base[r]);
                }
                for fid in 0..m.n_funcs {
                    let r = fs.of_id.get(fid).copied().unwrap_or(u32::MAX);
                    if r == u32::MAX || !fs.live[r as usize] {
                        continue;
                    }
                    let w_off = p.func_off[fid];
                    func_word_offs[fid] = w_off;
                    let code_len = (rank_len_words[r as usize] as usize) * 4;
                    let hash = m
                        .names
                        .get(fid)
                        .filter(|s| !s.is_empty())
                        .map_or_else(|| sym_hash(&format!("__fn_{fid}")), |s| sym_hash(s));
                    fns.push(JitFnEntry {
                        sym_hash: hash,
                        func_id: fid as u32,
                        text_off: (w_off as usize) * 4,
                        code_len,
                        slot_cap: code_len,
                    });
                }
            }
            _ => {
                let mut by_off: Vec<(u32, u32)> = Vec::with_capacity(m.n_funcs);
                for (fid, &op0) in func_first.iter().enumerate() {
                    if (op0 as usize) < n_ops {
                        let w_off = plan.op_off[op0 as usize];
                        func_word_offs[fid] = w_off;
                        by_off.push((w_off, fid as u32));
                    }
                }
                by_off.sort_unstable();
                for (k, &(w_off, fid)) in by_off.iter().enumerate() {
                    let end_w = by_off[k + 1..]
                        .iter()
                        .find(|&&(nw, _)| nw > w_off)
                        .map_or(plan.total_words, |&(nw, _)| nw);
                    let code_len = (end_w.saturating_sub(w_off) as usize) * 4;
                    let hash = m
                        .names
                        .get(fid as usize)
                        .filter(|s| !s.is_empty())
                        .map_or_else(|| sym_hash(&format!("__fn_{fid}")), |s| sym_hash(s));
                    fns.push(JitFnEntry {
                        sym_hash: hash,
                        func_id: fid,
                        text_off: (w_off as usize) * 4,
                        code_len,
                        slot_cap: code_len,
                    });
                }
            }
        }

        // Helper to resolve a `RelocTarget` to its live virtual address.
        let resolve_target = |t: RelocTarget, addend: u32| -> u64 {
            let base = match t {
                RelocTarget::Func(f) => {
                    let w = func_word_offs.get(f.0 as usize).copied().unwrap_or(0);
                    if w == u32::MAX { text_vm } else { text_vm + 4 * w as u64 }
                }
                RelocTarget::Rodata(off) => ro_vm + off as u64,
                RelocTarget::Data(off) => data_vm + off as u64,
            };
            base.wrapping_add(addend as u64)
        };

        // Build immutable `.data` snapshot with all relocations resolved in-memory.
        let mut data_init = m.data.clone();
        for r in &m.relocs {
            let at = r.at as usize;
            if at + 8 <= data_init.len() {
                let v = resolve_target(r.target, r.addend);
                data_init[at..at + 8].copy_from_slice(&v.to_le_bytes());
            }
        }

        // Build real per-thread TLS template & `pthread_key_create` metadata when TLVs exist.
        let tdata_aligned = align_up(m.tdata.len(), 16);
        let tlv_meta = if !m.tlvs.is_empty() {
            let mut tlv_init = vec![0u8; (tdata_aligned + m.tbss_len as usize).max(16)];
            if !m.tdata.is_empty() {
                tlv_init[..m.tdata.len()].copy_from_slice(&m.tdata);
            }
            for r in &m.tdata_relocs {
                let at = r.at as usize;
                if at + 8 <= tlv_init.len() {
                    let v = resolve_target(r.target, r.addend);
                    tlv_init[at..at + 8].copy_from_slice(&v.to_le_bytes());
                }
            }
            let mut key: PthreadKey = 0;
            // SAFETY: valid pointer to `key` and valid `extern "C"` destructor.
            let rc = unsafe { pthread_key_create(&mut key, Some(jit_tlv_destructor)) };
            if rc != 0 {
                unsafe {
                    munmap(text_ptr as *mut c_void, text_cap);
                    munmap(data_ptr as *mut c_void, data_cap);
                }
                return Err(format!("pthread_key_create failed with errno {rc}"));
            }
            let init_ptr = tlv_init.as_ptr();
            let init_len = tlv_init.len();
            let meta_ptr = Box::into_raw(Box::new(JitTlvMeta {
                helper_fn: jit_tlv_get_addr as *const () as u64,
                key,
                init_ptr,
                init_len,
                _init_buf: tlv_init,
            }));
            for (i, tlv) in m.tlvs.iter().enumerate() {
                let slot_off = if tlv.zero { tdata_aligned + tlv.off as usize } else { tlv.off as usize };
                let desc_off = tvars_off + i * 24;
                // SAFETY: `desc_off + 24 <= data_cap`.
                unsafe {
                    ptr::write_unaligned(data_ptr.add(desc_off) as *mut JitTlvDesc, JitTlvDesc {
                        thunk_addr: tlv_thunk_addr,
                        meta: meta_ptr as *const JitTlvMeta,
                        slot_off: slot_off as u64,
                    });
                }
            }
            Some(meta_ptr)
        } else {
            None
        };

        // Emit & register DWARF `.eh_frame` + `.gcc_except_table` for live `catch_unwind` / `panic!` support!
        let mut registered_fdes: Vec<*const c_void> = Vec::new();
        if want_unwind {
            let total_bytes = (plan.total_words as u64) * 4;
            let op_byte = |i: u32| -> u64 {
                if (i as usize) >= n_ops {
                    total_bytes
                } else if fr.is_some() {
                    // SAFETY: every kept op offset was written by `emit_code_words`.
                    (unsafe { kept_off[i as usize].assume_init() } as u64) * 4
                } else {
                    (plan.op_off[i as usize] as u64) * 4
                }
            };
            if !lsda_bytes.is_empty() {
                patch_lsda_offsets(&mut lsda_bytes, &lsda_recs, op_byte);
                // SAFETY: `lsda_off + lsda_bytes.len() <= data_cap`.
                unsafe {
                    ptr::copy_nonoverlapping(lsda_bytes.as_ptr(), data_ptr.add(lsda_off), lsda_bytes.len());
                }
            }
            let eh_vaddr = data_ptr as u64 + eh_off as u64;
            let lsda_vaddr = data_ptr as u64 + lsda_off as u64;
            let pers_vaddr = m.personality.and_then(|(f, _)| {
                let w = func_word_offs.get(f.0 as usize).copied()?;
                (w != u32::MAX).then_some(text_vm + 4 * w as u64)
            });
            // SAFETY: `eh_off + eh_frame_size <= data_cap`, pre-zeroed by `mmap(MAP_ANON)`.
            let eh_slice = unsafe { std::slice::from_raw_parts_mut(data_ptr.add(eh_off), eh_frame_size) };
            let n_live = live_fns.len();
            write_eh_frame_section(
                eh_slice,
                &cie_bytes,
                cie1_off,
                pers_field_off,
                pers_vaddr,
                eh_vaddr,
                lsda_vaddr,
                &fde_offs,
                (0..n_live).map(|idx| {
                    let s = live_fns[idx].0;
                    let end_ref = live_fns.get(idx + 1).map_or(n_ops as u32, |next| next.0);
                    let sb = op_byte(s);
                    let eb = op_byte(end_ref);
                    (text_vm + sb, eb.saturating_sub(sb), live_fns[idx].3, live_fns[idx].4)
                }),
                false,
            );
            #[cfg(target_os = "macos")]
            {
                registered_fdes.reserve(fde_offs.len());
                for &fo in &fde_offs {
                    // SAFETY: each FDE is valid DWARF inside `data_ptr` and deregistered in `Drop`.
                    let ptr = unsafe { data_ptr.add(eh_off + fo as usize) as *const c_void };
                    unsafe { __register_frame(ptr) };
                    registered_fdes.push(ptr);
                }
            }
        }

        let entry_addr = text_vm + 4 * plan.entry_off as u64;
        let emit_ms = t_emit.elapsed().as_secs_f64() * 1e3;
        let total_ms = t_all.elapsed().as_secs_f64() * 1e3;

        let mut img = Self {
            text_ptr,
            text_cap,
            data_ptr,
            data_cap,
            data_off,
            data_init,
            tlv_meta,
            registered_fdes,
            entry_addr,
            cave_off: cave_start,
            cave_cap,
            layout,
            func_word_offs,
            fns,
            stats: JitLoadStats {
                plan_ms,
                emit_ms,
                total_ms,
                text_bytes: code_bytes,
                cave_bytes: cave_cap,
                data_bytes: data_cap,
                registered_fdes: fde_offs.len(),
            },
        };
        img.reset_data();
        Ok(img)
    }

    /// Native-function (`concorde-opt` `NativeFn` + mixed stencil fallback + `func_order`) path for [`JitImage::load`].
    fn load_native(
        m: &ModuleBuf,
        cfg: JitConfig,
        t_all: Instant,
        dylib_handles: Vec<*mut c_void>,
    ) -> Result<Self, String> {
        let t_plan = Instant::now();
        let be = CpuBackend::new().dead_strip(cfg.dead_strip);
        let owned_funcs = (m.n_ops > 0).then(|| Funcs::reachable(m));
        let fr = owned_funcs.as_ref();
        let nlayout = crate::native::plan_native_layout(&be, m, cfg.dead_strip, fr)?;
        let plan_ms = t_plan.elapsed().as_secs_f64() * 1e3;

        // Mark imports referenced by live `NativeFn`s and live stencil-fallback functions.
        let ops = m.ops();
        let n_ops = m.n_ops;
        let func_first = &m.func_first_op.as_slice()[..m.n_funcs];
        let mut live_imp = vec![false; m.imports.len()];
        for &fid in &nlayout.order {
            let i = fid as usize;
            if let Some(Some(nf)) = m.native_fns.get(i) {
                for r in &nf.relocs {
                    match *r {
                        NativeReloc::CallExt { import, .. } | NativeReloc::ExtDataGot { import, .. } => {
                            if (import as usize) < live_imp.len() {
                                live_imp[import as usize] = true;
                            }
                        }
                        _ => {}
                    }
                }
            } else if let Some((s, e)) = crate::native::stencil_op_range(func_first, ops, n_ops, fr, i) {
                for op in &ops[s..e] {
                    if (op.code == OP_CALLEXT || (op.code == OP_GLOBALADDR && (op.flags & 7) == 2))
                        && (op.a as usize) < live_imp.len()
                    {
                        live_imp[op.a as usize] = true;
                    }
                }
            }
        }

        // Plan DWARF `.eh_frame` + `.gcc_except_table` when unwinding personality is present.
        let want_unwind = cfg.register_unwind && m.personality.is_some() && !nlayout.order.is_empty();
        let mut lsda_bytes = Vec::new();
        let mut eh_entries: Vec<(u32, u32, Vec<u8>, u32)> = Vec::new(); // (w_off, w_len, cfi, lsda_off)
        let mut cie_bytes = Vec::new();
        let mut cie1_off = 0u32;
        let mut pers_field_off = 0u32;
        let mut fde_offs = Vec::new();
        let mut eh_frame_size = 0usize;
        if want_unwind {
            eh_entries.reserve(nlayout.order.len());
            for &fid in &nlayout.order {
                let i = fid as usize;
                let w_off = nlayout.fn_word_off[i];
                let w_len = nlayout.fn_word_len[i];
                if w_len == 0 {
                    continue;
                }
                let (cfi, lsda_off) = if let Some(Some(nf)) = m.native_fns.get(i) {
                    let cfi = crate::native::aarch64_cfi_for_native(nf.unwind);
                    let lo = if !nf.call_sites.is_empty() {
                        let o = lsda_bytes.len() as u32;
                        lsda_bytes.extend_from_slice(&crate::native::build_native_lsda_bytes(w_len, &nf.call_sites));
                        o
                    } else {
                        u32::MAX
                    };
                    (cfi, lo)
                } else if let Some((s, e)) = crate::native::stencil_op_range(func_first, ops, n_ops, fr, i) {
                    let prologue = ops.get(s).copied().unwrap_or_default();
                    let cfi = aarch64_cfi_for_prologue(prologue).to_vec();
                    let lo = if let Some(bytes) =
                        crate::native::build_stencil_lsda_bytes(&be, m, &nlayout, s, e, w_len)?
                    {
                        let o = lsda_bytes.len() as u32;
                        lsda_bytes.extend_from_slice(&bytes);
                        o
                    } else {
                        u32::MAX
                    };
                    (cfi, lo)
                } else {
                    continue;
                };
                eh_entries.push((w_off, w_len, cfi, lsda_off));
            }
            if !eh_entries.is_empty() {
                let (cb, c1, pf) = build_dwarf_cies(false, true);
                cie_bytes = cb;
                cie1_off = c1;
                pers_field_off = pf;
                eh_frame_size = cie_bytes.len();
                fde_offs.reserve(eh_entries.len());
                for (_, _, cfi, lsda_off) in &eh_entries {
                    fde_offs.push(eh_frame_size as u32);
                    eh_frame_size += fde_byte_len(cfi, *lsda_off != u32::MAX);
                }
                eh_frame_size += 4; // 0-length terminator
            }
        }

        let code_bytes = (nlayout.total_words as usize) * 4;
        let thunk_off = align_up(code_bytes, 16);
        let cave_start = thunk_off + TLV_TRAMPOLINE_BYTES;
        let cave_cap = align_up(cfg.code_cave_bytes.max(4096), 16);
        let text_cap = align_up(cave_start + cave_cap, PAGE16K);

        let ro_len = align_up(m.rodata.len().max(16), 16);
        let got_off = align_up(ro_len, 16);
        let got_len = align_up((m.imports.len() * 8).max(16), 16);
        let data_off = align_up(got_off + got_len, 16);
        let data_len = align_up(m.data.len().max(16), 16);
        let tvars_off = align_up(data_off + data_len, 16);
        let tvars_len = align_up(m.tlvs.len() * 24, 16);
        let eh_off = align_up(tvars_off + tvars_len, 16);
        let eh_len = align_up(eh_frame_size, 16);
        let lsda_off = align_up(eh_off + eh_len, 16);
        let lsda_len = align_up(lsda_bytes.len(), 16);
        let data_cap = align_up((lsda_off + lsda_len).max(PAGE16K), PAGE16K);

        let (text_ptr, data_ptr) = alloc_jit_regions(text_cap, data_cap)?;
        let text_vm = text_ptr as u64;
        let ro_vm = data_ptr as u64;
        let got_vm = data_ptr as u64 + got_off as u64;
        let data_vm = data_ptr as u64 + data_off as u64;
        let tvars_rel = (tvars_off - data_off) as u64;

        let mut layout = [0u64; N_LAYOUT];
        layout[LF_TEXT_OFF as usize] = 0;
        layout[LF_TEXT_WORDS as usize] = nlayout.total_words as u64;
        layout[LF_TEXT_VM as usize] = text_vm;
        layout[LF_RODATA_VM as usize] = ro_vm;
        layout[LF_GOT_VM as usize] = got_vm;
        layout[LF_DATA_VM as usize] = data_vm;
        layout[LF_TVARS_REL as usize] = tvars_rel;

        let t_emit = Instant::now();
        let mut code_words = vec![0u32; nlayout.total_words as usize];
        if let Err(e) = crate::native::emit_native_words(&be, m, fr, &nlayout, &layout, None, &mut code_words) {
            unsafe {
                munmap(text_ptr as *mut c_void, text_cap);
                munmap(data_ptr as *mut c_void, data_cap);
            }
            return Err(e);
        }

        let tlv_thunk_addr = text_vm + thunk_off as u64;
        let tramp_body = build_tlv_trampoline_words();
        let mut tramp_full = [ARM64_NOP; 36];
        tramp_full[..32].copy_from_slice(&tramp_body);
        tramp_full[32] = 0xD65F_03C0; // ret
        jit_write_protect(false);
        // SAFETY: `text_ptr` is `MAP_JIT` with write access enabled and capacity `text_cap`.
        unsafe {
            if !code_words.is_empty() {
                ptr::copy_nonoverlapping(code_words.as_ptr() as *const u8, text_ptr, code_bytes);
            }
            ptr::copy_nonoverlapping(tramp_full.as_ptr() as *const u8, text_ptr.add(thunk_off), TLV_TRAMPOLINE_BYTES);
            let cave_words = std::slice::from_raw_parts_mut(text_ptr.add(cave_start) as *mut u32, cave_cap / 4);
            cave_words.fill(ARM64_NOP);
        }
        jit_write_protect(true);
        icache_invalidate(text_ptr as *mut c_void, cave_start + cave_cap);

        if !m.rodata.is_empty() {
            // SAFETY: `m.rodata.len() <= ro_len <= data_cap`.
            unsafe {
                ptr::copy_nonoverlapping(m.rodata.as_ptr(), data_ptr, m.rodata.len());
            }
        }

        for (i, sym) in m.imports.iter().enumerate() {
            let addr = if sym == "__tlv_bootstrap" || sym == "___tlv_bootstrap" {
                tlv_thunk_addr
            } else if sym == "___dso_handle" || sym == "__dso_handle" {
                text_vm
            } else if live_imp[i] {
                match resolve_darwin_sym(sym, &dylib_handles) {
                    Ok(a) => a,
                    Err(e) => {
                        unsafe {
                            munmap(text_ptr as *mut c_void, text_cap);
                            munmap(data_ptr as *mut c_void, data_cap);
                        }
                        return Err(e);
                    }
                }
            } else {
                0
            };
            // SAFETY: `got_off + 8 * i + 8 <= data_cap`.
            unsafe {
                ptr::write_unaligned(data_ptr.add(got_off + i * 8) as *mut u64, addr);
            }
        }

        let func_word_offs = nlayout.fn_word_off;
        let mut fns = Vec::with_capacity(nlayout.order.len());
        for &fid in &nlayout.order {
            let i = fid as usize;
            let w_off = func_word_offs[i];
            let code_len = (nlayout.fn_word_len[i] as usize) * 4;
            let hash = m
                .names
                .get(i)
                .filter(|s| !s.is_empty())
                .map_or_else(|| sym_hash(&format!("__fn_{fid}")), |s| sym_hash(s));
            fns.push(JitFnEntry {
                sym_hash: hash,
                func_id: fid,
                text_off: (w_off as usize) * 4,
                code_len,
                slot_cap: code_len,
            });
        }

        let resolve_target = |t: RelocTarget, addend: u32| -> u64 {
            let base = match t {
                RelocTarget::Func(f) => {
                    let w = func_word_offs.get(f.0 as usize).copied().unwrap_or(0);
                    if w == u32::MAX { text_vm } else { text_vm + 4 * w as u64 }
                }
                RelocTarget::Rodata(off) => ro_vm + off as u64,
                RelocTarget::Data(off) => data_vm + off as u64,
            };
            base.wrapping_add(addend as u64)
        };

        let mut data_init = m.data.clone();
        for r in &m.relocs {
            let at = r.at as usize;
            if at + 8 <= data_init.len() {
                let v = resolve_target(r.target, r.addend);
                data_init[at..at + 8].copy_from_slice(&v.to_le_bytes());
            }
        }

        let tdata_aligned = align_up(m.tdata.len(), 16);
        let tlv_meta = if !m.tlvs.is_empty() {
            let mut tlv_init = vec![0u8; (tdata_aligned + m.tbss_len as usize).max(16)];
            if !m.tdata.is_empty() {
                tlv_init[..m.tdata.len()].copy_from_slice(&m.tdata);
            }
            for r in &m.tdata_relocs {
                let at = r.at as usize;
                if at + 8 <= tlv_init.len() {
                    let v = resolve_target(r.target, r.addend);
                    tlv_init[at..at + 8].copy_from_slice(&v.to_le_bytes());
                }
            }
            let mut key: PthreadKey = 0;
            // SAFETY: valid pointer to `key` and valid `extern "C"` destructor.
            let rc = unsafe { pthread_key_create(&mut key, Some(jit_tlv_destructor)) };
            if rc != 0 {
                unsafe {
                    munmap(text_ptr as *mut c_void, text_cap);
                    munmap(data_ptr as *mut c_void, data_cap);
                }
                return Err(format!("pthread_key_create failed with errno {rc}"));
            }
            let init_ptr = tlv_init.as_ptr();
            let init_len = tlv_init.len();
            let meta_ptr = Box::into_raw(Box::new(JitTlvMeta {
                helper_fn: jit_tlv_get_addr as *const () as u64,
                key,
                init_ptr,
                init_len,
                _init_buf: tlv_init,
            }));
            for (i, tlv) in m.tlvs.iter().enumerate() {
                let slot_off = if tlv.zero { tdata_aligned + tlv.off as usize } else { tlv.off as usize };
                let desc_off = tvars_off + i * 24;
                // SAFETY: `desc_off + 24 <= data_cap`.
                unsafe {
                    ptr::write_unaligned(data_ptr.add(desc_off) as *mut JitTlvDesc, JitTlvDesc {
                        thunk_addr: tlv_thunk_addr,
                        meta: meta_ptr as *const JitTlvMeta,
                        slot_off: slot_off as u64,
                    });
                }
            }
            Some(meta_ptr)
        } else {
            None
        };

        let mut registered_fdes: Vec<*const c_void> = Vec::new();
        if !eh_entries.is_empty() {
            if !lsda_bytes.is_empty() {
                // SAFETY: `lsda_off + lsda_bytes.len() <= data_cap`.
                unsafe {
                    ptr::copy_nonoverlapping(lsda_bytes.as_ptr(), data_ptr.add(lsda_off), lsda_bytes.len());
                }
            }
            let eh_vaddr = data_ptr as u64 + eh_off as u64;
            let lsda_vaddr = data_ptr as u64 + lsda_off as u64;
            let pers_vaddr = m.personality.and_then(|(f, _)| {
                let w = func_word_offs.get(f.0 as usize).copied()?;
                (w != u32::MAX).then_some(text_vm + 4 * w as u64)
            });
            // SAFETY: `eh_off + eh_frame_size <= data_cap`, pre-zeroed by `mmap(MAP_ANON)`.
            let eh_slice = unsafe { std::slice::from_raw_parts_mut(data_ptr.add(eh_off), eh_frame_size) };
            write_eh_frame_section_cfi(
                eh_slice,
                &cie_bytes,
                cie1_off,
                pers_field_off,
                pers_vaddr,
                eh_vaddr,
                lsda_vaddr,
                &fde_offs,
                eh_entries.iter().map(|(w_off, w_len, cfi, lo)| {
                    (text_vm + 4 * *w_off as u64, 4 * *w_len as u64, cfi.as_slice(), *lo)
                }),
            );
            #[cfg(target_os = "macos")]
            {
                registered_fdes.reserve(fde_offs.len());
                for &fo in &fde_offs {
                    // SAFETY: each FDE is valid DWARF inside `data_ptr` and deregistered in `Drop`.
                    let ptr = unsafe { data_ptr.add(eh_off + fo as usize) as *const c_void };
                    unsafe { __register_frame(ptr) };
                    registered_fdes.push(ptr);
                }
            }
        }

        let entry_addr = text_vm + 4 * nlayout.entry_off as u64;
        let emit_ms = t_emit.elapsed().as_secs_f64() * 1e3;
        let total_ms = t_all.elapsed().as_secs_f64() * 1e3;

        let mut img = Self {
            text_ptr,
            text_cap,
            data_ptr,
            data_cap,
            data_off,
            data_init,
            tlv_meta,
            registered_fdes,
            entry_addr,
            cave_off: cave_start,
            cave_cap,
            layout,
            func_word_offs,
            fns,
            stats: JitLoadStats {
                plan_ms,
                emit_ms,
                total_ms,
                text_bytes: code_bytes,
                cave_bytes: cave_cap,
                data_bytes: data_cap,
                registered_fdes: fde_offs.len(),
            },
        };
        img.reset_data();
        Ok(img)
    }

    /// Reset writable `.data` and the calling thread's TLS block back to their immutable initial snapshots (`< 5 µs`).
    pub fn reset_data(&mut self) {
        // SAFETY: `data_off + data_init.len() <= data_cap`.
        unsafe {
            if !self.data_init.is_empty() {
                ptr::copy_nonoverlapping(
                    self.data_init.as_ptr(),
                    self.data_ptr.add(self.data_off),
                    self.data_init.len(),
                );
            }
            if let Some(meta_ptr) = self.tlv_meta {
                let meta = &*meta_ptr;
                let cur = pthread_getspecific(meta.key) as *mut u8;
                if !cur.is_null() && meta.init_len > 0 {
                    ptr::copy_nonoverlapping(meta.init_ptr, cur, meta.init_len);
                }
            }
        }
    }

    /// Look up a live function entry by its 64-bit symbol hash.
    #[inline]
    pub fn find_fn(&self, hash: u64) -> Option<&JitFnEntry> {
        self.fns.iter().find(|f| f.sym_hash == hash)
    }

    /// Live virtual address of a function by its 64-bit symbol hash.
    #[inline]
    pub fn fn_addr(&self, hash: u64) -> Option<u64> {
        self.find_fn(hash).map(|f| self.text_ptr as u64 + f.text_off as u64)
    }

    /// Execute the compiled entry function (`main(argc, argv) -> i32`) directly in memory with **0 disk writes**.
    /// Resets writable `.data`/`.bss`/TLS state from the immutable snapshot before invoking `main`.
    pub fn run(&mut self, args: &[&str]) -> Result<i32, String> {
        self.reset_data();
        let mut c_args: Vec<CString> = Vec::with_capacity(args.len().max(1));
        if args.is_empty() {
            c_args.push(CString::new("concorde_jit").unwrap());
        } else {
            for &a in args {
                c_args.push(CString::new(a).map_err(|_| format!("NUL byte in arg {a:?}"))?);
            }
        }
        let mut argv: Vec<*mut c_char> = c_args.iter().map(|s| s.as_ptr() as *mut c_char).collect();
        argv.push(ptr::null_mut());
        let argc = c_args.len() as i32;
        #[cfg(target_os = "macos")]
        // SAFETY: `argv` and `c_args` outlive `_args_guard`; host `_NSGetArgc`/`_NSGetArgv` are restored on drop.
        let _args_guard = unsafe { DarwinArgsGuard::install(argc, argv.as_mut_ptr()) };
        // SAFETY: `self.entry_addr` points to valid ARM64 machine code inside our executable `MAP_JIT` region.
        let f: extern "C" fn(i32, *const *const c_char) -> i32 = unsafe { std::mem::transmute(self.entry_addr) };
        let rc = f(argc, argv.as_ptr() as *const *const c_char);
        // SAFETY: flush any buffered C stdout/stderr output cleanly.
        unsafe { fflush(ptr::null_mut()) };
        Ok(rc)
    }

    /// Execute `main(argc, argv)` inside a CoW `fork()` child process with **0 disk writes**, isolating
    /// `std::process::exit(code)`, signals, stdout/stderr, and memory mutations so the parent resident JIT & compiler
    /// session survives cleanly forever (macOS Apple Silicon shares `MAP_JIT` zero-copy across `fork()`).
    pub fn run_isolated(&mut self, args: &[&str]) -> Result<i32, String> {
        self.reset_data();
        let mut c_args: Vec<CString> = Vec::with_capacity(args.len().max(1));
        if args.is_empty() {
            c_args.push(CString::new("concorde_jit").unwrap());
        } else {
            for &a in args {
                c_args.push(CString::new(a).map_err(|_| format!("NUL byte in arg {a:?}"))?);
            }
        }
        let mut argv: Vec<*mut c_char> = c_args.iter().map(|s| s.as_ptr() as *mut c_char).collect();
        argv.push(ptr::null_mut());
        let argc = c_args.len() as i32;

        // Flush parent stdio BEFORE `fork()` so buffered parent output is never duplicated in the child.
        unsafe { fflush(ptr::null_mut()) };
        // SAFETY: child immediately invokes compiled `main`, flushes stdio, and calls `_exit`.
        let pid = unsafe { fork() };
        if pid < 0 {
            return Err(format!("fork() failed: {}", std::io::Error::last_os_error()));
        }
        if pid == 0 {
            jit_write_protect(true);
            #[cfg(target_os = "macos")]
            // SAFETY: in the single-threaded forked child, bind libdyld's `_NSGetArgc`/`_NSGetArgv` so macOS
            // `std::env::args()` sees the JIT program's `(argc, argv)` instead of host `concorde`'s CLI flags.
            unsafe {
                *_NSGetArgc() = argc;
                *_NSGetArgv() = argv.as_mut_ptr();
            }
            // SAFETY: `entry_addr` is live executable ARM64 code inherited across `fork()`.
            let f: extern "C" fn(i32, *const *const c_char) -> i32 = unsafe { std::mem::transmute(self.entry_addr) };
            let rc = f(argc, argv.as_ptr() as *const *const c_char);
            unsafe {
                fflush(ptr::null_mut());
                _exit(rc);
            }
        }
        let mut status: c_int = 0;
        let r = unsafe { waitpid(pid, &mut status, 0) };
        if r < 0 {
            return Err(format!("waitpid({pid}) failed: {}", std::io::Error::last_os_error()));
        }
        if (status & 0x7F) == 0 {
            Ok((status >> 8) & 0xFF)
        } else {
            let sig = status & 0x7F;
            Err(format!("JIT child terminated by signal {sig}"))
        }
    }

    /// Call a 2-argument `extern "C" fn(i64, i64) -> i64` function in-memory by symbol hash (resets data first).
    pub fn call_i64(&mut self, hash: u64, a0: i64, a1: i64) -> Result<i64, String> {
        let addr = self.fn_addr(hash).ok_or_else(|| format!("JIT function {hash:#018x} not found"))?;
        self.reset_data();
        // SAFETY: caller ensures symbol matches `(i64, i64) -> i64` ABI.
        let f: extern "C" fn(i64, i64) -> i64 = unsafe { std::mem::transmute(addr) };
        Ok(f(a0, a1))
    }

    /// Live hot-patch a function in `MAP_JIT` RAM using pre-encoded ARM64 instruction words and optional relocations
    /// (**0 disk writes**, `< 0.1 ms`!).
    ///
    /// Patches in-place when `new_words.len() * 4 <= slot_cap`; otherwise appends into the live in-memory code cave
    /// and overwrites the old entry with a 4-byte `b <cave>` trampoline.
    pub fn patch_fn(
        &mut self,
        hash: u64,
        new_words: &[u32],
        relocs: &[JitReloc],
    ) -> Result<JitPatchReport, String> {
        let t0 = Instant::now();
        if new_words.is_empty() {
            return Err("patch_fn requires at least 1 instruction word".into());
        }
        let idx = self
            .fns
            .iter()
            .position(|f| f.sym_hash == hash)
            .ok_or_else(|| format!("JIT symbol {hash:#018x} not found"))?;
        let entry = self.fns[idx];
        let new_bytes = new_words.len() * 4;
        let in_place = new_bytes <= entry.slot_cap;
        let (dst_off, dst_vaddr) = if in_place {
            (entry.text_off, self.text_ptr as u64 + entry.text_off as u64)
        } else {
            if entry.slot_cap < 4 {
                return Err(format!("JIT slot {hash:#018x} ({} B) too small for 4-byte trampoline", entry.slot_cap));
            }
            let need = align_up(new_bytes, 16);
            if need > self.cave_cap {
                return Err(format!("JIT code cave exhausted (need {need} B, {} B remaining)", self.cave_cap));
            }
            (self.cave_off, self.text_ptr as u64 + self.cave_off as u64)
        };

        // Apply any caller-supplied relocations against the exact final `dst_vaddr`.
        let mut words = new_words.to_vec();
        for r in relocs {
            let pc = dst_vaddr + 4 * r.word_off as u64;
            match r.kind {
                JitRelocKind::Branch26 => {
                    if r.word_off >= words.len() {
                        return Err("JitReloc::Branch26 word_off OOB".into());
                    }
                    let rel = ((r.target_addr as i64).wrapping_sub(pc as i64)) >> 2;
                    if !(-(1 << 25)..(1 << 25)).contains(&rel) {
                        return Err("JitReloc::Branch26 out of +-128 MiB range".into());
                    }
                    words[r.word_off] = (words[r.word_off] & 0xFC00_0000) | ((rel & 0x03FF_FFFF) as u32);
                }
                JitRelocKind::AdrpAdd | JitRelocKind::AdrpLdr64 => {
                    if r.word_off + 1 >= words.len() {
                        return Err("JitReloc::Adrp* word_off OOB".into());
                    }
                    let pg = ((r.target_addr >> 12) as i64).wrapping_sub((pc >> 12) as i64);
                    if !(-(1 << 20)..(1 << 20)).contains(&pg) {
                        return Err("JitReloc::Adrp out of +-4 GiB range".into());
                    }
                    words[r.word_off] = (words[r.word_off] & 0x9F00_001F)
                        | (((pg & 3) as u32) << 29)
                        | ((((pg >> 2) & 0x7FFFF) as u32) << 5);
                    let pageoff = if r.kind == JitRelocKind::AdrpLdr64 {
                        ((r.target_addr & 0xFFF) >> 3) as u32
                    } else {
                        (r.target_addr & 0xFFF) as u32
                    };
                    words[r.word_off + 1] = (words[r.word_off + 1] & !0x003F_FC00) | ((pageoff & 0xFFF) << 10);
                }
            }
        }

        // Write into `MAP_JIT` under W^X toggle and flush icache.
        jit_write_protect(false);
        // SAFETY: `dst_off + new_bytes <= text_cap`, write-protect is disabled.
        unsafe {
            ptr::copy_nonoverlapping(words.as_ptr() as *const u8, self.text_ptr.add(dst_off), new_bytes);
            if in_place {
                let slack = entry.slot_cap.saturating_sub(new_bytes);
                if slack > 0 {
                    let nops = std::slice::from_raw_parts_mut(self.text_ptr.add(dst_off + new_bytes) as *mut u32, slack / 4);
                    nops.fill(ARM64_NOP);
                }
            } else {
                let entry_vaddr = self.text_ptr as u64 + entry.text_off as u64;
                let b_word = encode_arm64_b(entry_vaddr, dst_vaddr).map_err(|e| e.to_string())?;
                ptr::write_unaligned(self.text_ptr.add(entry.text_off) as *mut u32, b_word);
                let need = align_up(new_bytes, 16);
                self.cave_off += need;
                self.cave_cap -= need;
            }
        }
        jit_write_protect(true);
        // SAFETY: invalidate freshly modified executable cache lines.
        unsafe {
            icache_invalidate(
                self.text_ptr.add(dst_off) as *mut c_void,
                if in_place { entry.slot_cap } else { new_bytes },
            );
            if !in_place {
                icache_invalidate(self.text_ptr.add(entry.text_off) as *mut c_void, 4);
            }
        }
        self.fns[idx].code_len = new_bytes;
        Ok(JitPatchReport { in_place, bytes_written: new_bytes, patch_ms: t0.elapsed().as_secs_f64() * 1e3 })
    }

    /// High-level live IR hot-patcher: measures & compiles `ops` directly at the exact in-memory target address
    /// (in-place or code cave) resolving all internal calls/globals/GOT/TLVs against this live `JitImage`, then
    /// patches `MAP_JIT` in `< 0.1 ms` with **0 disk writes**.
    pub fn patch_ir_fn(
        &mut self,
        hash: u64,
        ops: &[Op],
        block_first: &[u32],
        raw_a64: &[u32],
    ) -> Result<JitPatchReport, String> {
        self.patch_ir_fn_with_rodata(hash, ops, block_first, raw_a64, &[], 0)
    }

    /// Like [`Self::patch_ir_fn`], additionally placing brand-new `extra_rodata` bytes (16-byte aligned) in the
    /// live `MAP_JIT` code cave and redirecting any `OP_GLOBALADDR(sub=1, off)` with `off >= base_rodata_len` to
    /// `cave_rodata_vaddr + (off - base_rodata_len)`.
    pub fn patch_ir_fn_with_rodata(
        &mut self,
        hash: u64,
        ops: &[Op],
        block_first: &[u32],
        raw_a64: &[u32],
        extra_rodata: &[u8],
        base_rodata_len: u32,
    ) -> Result<JitPatchReport, String> {
        let entry = *self.find_fn(hash).ok_or_else(|| format!("JIT symbol {hash:#018x} not found"))?;
        let text_vm = self.text_ptr as u64;
        let ro_need = if extra_rodata.is_empty() { 0 } else { align_up(extra_rodata.len(), 16) };
        if ro_need > self.cave_cap {
            return Err(format!("JIT code cave exhausted for extra_rodata (need {ro_need} B, {} B remaining)", self.cave_cap));
        }
        let ro_off = self.cave_off;
        let extra_redir = if extra_rodata.is_empty() {
            None
        } else {
            Some((base_rodata_len, text_vm + ro_off as u64))
        };
        let code_cave_off = self.cave_off + ro_need;
        let entry_far = entry.text_off as u64 >= (FAR_CALL_WORDS as u64 * 4);
        let est_len = measure_single_fn_bytes(ops, block_first, entry_far) as usize;
        let in_place = est_len <= entry.slot_cap;
        let target_vaddr = if in_place {
            text_vm + entry.text_off as u64
        } else {
            text_vm + code_cave_off as u64
        };

        let tab = Tables::new();
        let n = ops.len();
        let mut bh = vec![0u32; n.div_ceil(32).max(1)];
        if n > 0 {
            bh[0] |= 1;
        }
        for op in ops {
            if let Some(bid) = named_block(op)
                && let Some(&t) = block_first.get(bid as usize)
                && (t as usize) < n
            {
                bh[t as usize >> 5] |= 1u32 << (t & 31);
            }
        }
        let far_calls = target_vaddr.abs_diff(text_vm) >= (FAR_CALL_WORDS as u64 * 4);
        let mut ids = Vec::with_capacity(n);
        let mut offs = Vec::with_capacity(n + 1);
        let mut cur = 0u32;
        for i in 0..n {
            let (id, w, skip, skip_st, mov_d, ft) = measure_op_at(ops, &tab, &bh, block_first, i, 0, n, far_calls);
            ids.push((id, skip, skip_st, mov_d, ft));
            offs.push(cur);
            cur += w;
        }
        offs.push(cur);

        let code_need = if in_place { 0 } else { align_up((cur as usize) * 4, 16) };
        if ro_need + code_need > self.cave_cap {
            return Err(format!(
                "JIT code cave exhausted (need {} B, {} B remaining)",
                ro_need + code_need,
                self.cave_cap
            ));
        }

        let delta_w = ((target_vaddr - text_vm) / 4) as u32;
        let abs_offs: Vec<u32> = offs.iter().map(|&w| w + delta_w).collect();
        let ctx = EmitCtx {
            t: &tab,
            op_off: &[],
            block_first,
            func_first: &[],
            layout: &self.layout,
            func_off: Some(&self.func_word_offs),
            local: Some((0, &abs_offs[..n])),
            raw_a64,
            extra_rodata: extra_redir,
        };
        let mut words = vec![0u32; cur as usize];
        for i in 0..n {
            let (id, skip, skip_st, mov_d, ft) = ids[i];
            if ft {
                continue;
            }
            let w0 = offs[i] as usize;
            let nw = (offs[i + 1] - offs[i]) as usize;
            let op_i = with_far_call(with_short_branch(ops[i], i, 0, n, block_first), far_calls);
            let can_prev = skip == 0 && i > 0 && ((bh[i >> 5] >> (i & 31)) & 1) == 0;
            let mov_b = if can_prev { tab.forward_b_mov(&ops[i - 1], &op_i, id) } else { 0 };
            let fwd_x9 = can_prev && mov_b == 0 && tab.can_forward_x9(&ops[i - 1], &op_i, id);
            let pc = target_vaddr + 4 * w0 as u64;
            let st = emit_op_id(&ctx, &op_i, id, skip, skip_st, mov_b, fwd_x9, mov_d, &mut words[w0..w0 + nw], pc);
            if st.no_stencil || st.bad || st.bad_id {
                return Err(format!("JIT single-fn emit failed at op {i} ({:?}): {st:?}", op_i));
            }
        }
        if ro_need > 0 {
            jit_write_protect(false);
            // SAFETY: `ro_off + ro_need <= text_cap`, write-protect is disabled.
            unsafe {
                ptr::copy_nonoverlapping(extra_rodata.as_ptr(), self.text_ptr.add(ro_off), extra_rodata.len());
                if ro_need > extra_rodata.len() {
                    ptr::write_bytes(self.text_ptr.add(ro_off + extra_rodata.len()), 0, ro_need - extra_rodata.len());
                }
            }
            jit_write_protect(true);
            self.cave_off += ro_need;
            self.cave_cap -= ro_need;
        }
        self.patch_fn(hash, &words, &[])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::FuncBuilder;
    use crate::ir::Caps;
    use concorde_gpu::MetalContext;

    /// Build a standalone module with mutable static, rodata, libc `strlen` import, and `main() -> helper(10)`.
    fn build_jit_test_module(add_k: u64) -> ModuleBuf {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 512, funcs: 4, blocks: 8 }).unwrap();
        let main_id = m.declare_func();
        let helper_id = m.declare_func();
        m.entry_func = main_id.0;
        m.names = vec!["_main".into(), "_helper".into()];

        let counter_off = m.add_data(&5u64.to_le_bytes(), 8);
        let str_off = m.add_rodata(b"hello!\0", 1);
        let strlen_imp = m.import("_strlen");

        {
            let mut b = FuncBuilder::new(&mut m, main_id, 0);
            let cp = b.slot(TY_PTR);
            b.global_addr(cp, false, counter_off);
            let cv = b.slot(TY_I64);
            b.load(TY_I64, cv, cp, 0);
            let one = b.konst_new(TY_I64, 1);
            let cv2 = b.bin_new(OP_ADD, TY_I64, cv, one);
            b.store(TY_I64, cp, cv2, 0);

            let sp = b.slot(TY_PTR);
            b.global_addr(sp, true, str_off);
            let slen = b.call_ext(strlen_imp, &[(TY_PTR, sp)], Some(TY_I64)).unwrap();

            let ten = b.konst_new(TY_I64, 10);
            let h = b.call(helper_id, &[(TY_I64, ten)], Some(TY_I64)).unwrap();

            let s1 = b.bin_new(OP_ADD, TY_I64, cv2, slen);
            let s2 = b.bin_new(OP_ADD, TY_I64, s1, h);
            b.ret_val(TY_I64, s2);
            b.finish();
        }
        {
            let mut b = FuncBuilder::new(&mut m, helper_id, 0);
            let x = b.param(TY_I64, 0);
            let k = b.konst_new(TY_I64, add_k);
            let s = b.bin_new(OP_ADD, TY_I64, x, k);
            b.ret_val(TY_I64, s);
            b.finish();
        }
        m
    }

    #[test]
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn jit_compile_execute_and_live_hot_patch_zero_disk_writes() {
        let m0 = build_jit_test_module(20);
        let mut jit = JitImage::load(&m0, JitConfig::default()).unwrap();
        assert_eq!(jit.run(&["app"]).unwrap(), 42);
        assert_eq!(jit.run(&["app"]).unwrap(), 42);

        let m1 = build_jit_test_module(50);
        let h_start = m1.func_first_op.as_slice()[1] as usize;
        let rep1 = jit.patch_ir_fn(sym_hash("_helper"), &m1.ops()[h_start..], &[], &[]).unwrap();
        assert!(rep1.in_place, "same-size edit must patch in-place");
        assert!(rep1.patch_ms < 1.0, "live JIT patch must be < 1 ms (got {:.3} ms)", rep1.patch_ms);
        assert_eq!(jit.run(&["app"]).unwrap(), 72);

        let ctx = MetalContext::host_only();
        let mut m2 = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 8 }).unwrap();
        let f_big = m2.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m2, f_big, 0);
            let x = b.param(TY_I64, 0);
            let c9 = b.konst_new(TY_I64, 9);
            let p1 = b.bin_new(OP_MUL, TY_I64, x, c9);
            let c1 = b.konst_new(TY_I64, 1);
            let p2 = b.bin_new(OP_ADD, TY_I64, p1, c1);
            let z = b.konst_new(TY_I64, 0);
            let p3 = b.bin_new(OP_XOR, TY_I64, p2, z);
            let p4 = b.bin_new(OP_OR, TY_I64, p3, z);
            b.ret_val(TY_I64, p4);
            b.finish();
        }
        let rep2 = jit.patch_ir_fn(sym_hash("_helper"), m2.ops(), &[], &[]).unwrap();
        assert!(!rep2.in_place, "larger edit must relocate into in-memory code cave + 4B b trampoline");
        assert!(rep2.patch_ms < 1.0, "live code-cave JIT patch must be < 1 ms (got {:.3} ms)", rep2.patch_ms);
        assert_eq!(jit.run(&["app"]).unwrap(), 103);
        assert_eq!(jit.call_i64(sym_hash("_helper"), 10, 0).unwrap(), 91);
        assert_eq!(jit.run_isolated(&["app"]).unwrap(), 103);
    }

    #[test]
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn jit_tlv_and_isolated_process_exit_capture() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 2, blocks: 4 }).unwrap();
        let main_id = m.declare_func();
        m.entry_func = main_id.0;
        m.names = vec!["_main".into()];
        let tlv_idx = m.add_tlv(Some(&70u64.to_le_bytes()), 8, 8);
        let exit_imp = m.import("__exit");
        {
            let mut b = FuncBuilder::new(&mut m, main_id, 0);
            let tp = b.slot(TY_PTR);
            b.op(OP_TLSADDR, TY_PTR, 0, tp, tlv_idx, 0);
            let tv = b.slot(TY_I64);
            b.load(TY_I64, tv, tp, 0);
            let seven = b.konst_new(TY_I64, 7);
            let code = b.bin_new(OP_ADD, TY_I64, tv, seven);
            b.call_ext(exit_imp, &[(TY_I64, code)], None);
            b.ret();
            b.finish();
        }
        let mut jit = JitImage::load(&m, JitConfig::default()).unwrap();
        assert_eq!(jit.run_isolated(&["app"]).unwrap(), 77);
        assert_eq!(jit.run_isolated(&["app"]).unwrap(), 77);
    }

    #[test]
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn jit_real_std_got_extern_statics_malloc_multithread_tlv_and_unwind_frame() {
        // Exercise every real-`std` primitive in one in-memory `JitImage` (0 disk writes!):
        // - GOT indirect extern statics (`___stdoutp`, `_environ`, `___dso_handle`) via `OP_GLOBALADDR(sub=2)`
        // - libc `_malloc` + `_free` + `_fflush` via `OP_CALLEXT`
        // - Per-thread TLV isolation across 2 real OS threads (`tdata` init = 100, `tbss` init = 0)
        // - DWARF `.eh_frame` + `.gcc_except_table` registration (`__register_frame` / `__deregister_frame`)
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 512, funcs: 8, blocks: 16 }).unwrap();
        let main_id = m.declare_func();
        let tls_bump_id = m.declare_func();
        let pers_id = m.declare_func();
        m.entry_func = main_id.0;
        m.names = vec!["_main".into(), "_tls_bump".into(), "_pers".into()];
        m.set_personality(pers_id);

        let tlv_init = m.add_tlv(Some(&100u64.to_le_bytes()), 8, 8);
        let tlv_zero = m.add_tlv(None, 8, 8);
        let stdoutp_imp = m.import("___stdoutp");
        let environ_imp = m.import("_environ");
        let dso_imp = m.import("___dso_handle");
        let malloc_imp = m.import("_malloc");
        let free_imp = m.import("_free");
        let fflush_imp = m.import("_fflush");

        // `pers()` dummy personality so `JitImage` builds and registers real DWARF `.eh_frame` + LSDA!
        {
            let mut b = FuncBuilder::new(&mut m, pers_id, 0);
            let z = b.konst_new(TY_I64, 0);
            b.ret_val(TY_I64, z);
            b.finish();
        }
        // `tls_bump(delta) -> (*tlv_init += delta) + (*tlv_zero += 1)` (each OS thread gets its own copy!)
        {
            let mut b = FuncBuilder::new(&mut m, tls_bump_id, 0);
            let delta = b.param(TY_I64, 0);
            let p1 = b.slot(TY_PTR);
            b.op(OP_TLSADDR, TY_PTR, 0, p1, tlv_init, 0);
            let v1 = b.slot(TY_I64);
            b.load(TY_I64, v1, p1, 0);
            let v1n = b.bin_new(OP_ADD, TY_I64, v1, delta);
            b.store(TY_I64, p1, v1n, 0);

            let p2 = b.slot(TY_PTR);
            b.op(OP_TLSADDR, TY_PTR, 0, p2, tlv_zero, 0);
            let v2 = b.slot(TY_I64);
            b.load(TY_I64, v2, p2, 0);
            let one = b.konst_new(TY_I64, 1);
            let v2n = b.bin_new(OP_ADD, TY_I64, v2, one);
            b.store(TY_I64, p2, v2n, 0);

            let sum = b.bin_new(OP_ADD, TY_I64, v1n, v2n);
            b.ret_val(TY_I64, sum);
            b.finish();
        }
        // `main()`: verify `___stdoutp`, `_environ`, `___dso_handle` non-null, `fflush(*___stdoutp) == 0`,
        // `malloc(64)` write/read/`free`, and call `tls_bump(5)` with a landing pad!
        {
            let mut b = FuncBuilder::new(&mut m, main_id, 0);
            let lpad = b.new_block();
            // Load `FILE* stdout = *(___stdoutp)` via GOT indirect `OP_GLOBALADDR(sub=2)`
            let p_stdoutp = b.slot(TY_PTR);
            b.got_addr(p_stdoutp, stdoutp_imp);
            let stdout_fp = b.slot(TY_PTR);
            b.load(TY_PTR, stdout_fp, p_stdoutp, 0);
            let _fl = b.call_ext(fflush_imp, &[(TY_PTR, stdout_fp)], Some(TY_I32));

            // Touch `_environ` and `___dso_handle` via GOT
            let p_env = b.slot(TY_PTR);
            b.got_addr(p_env, environ_imp);
            let p_dso = b.slot(TY_PTR);
            b.got_addr(p_dso, dso_imp);

            // `p = malloc(64); *p = 23; x = *p; free(p);`
            let sz64 = b.konst_new(TY_I64, 64);
            let buf = b.call_ext(malloc_imp, &[(TY_I64, sz64)], Some(TY_PTR)).unwrap();
            let c23 = b.konst_new(TY_I64, 23);
            b.store(TY_I64, buf, c23, 0);
            let got = b.slot(TY_I64);
            b.load(TY_I64, got, buf, 0);
            b.call_ext(free_imp, &[(TY_PTR, buf)], None);

            // Call `tls_bump(5)` under landing pad -> `105 + 1 = 106`; return `106 + 23 = 129` (Wait: `p_env`/`p_dso` non-zero)
            let five = b.konst_new(TY_I64, 5);
            b.unwind = lpad.0 + 1;
            let tb = b.call(tls_bump_id, &[(TY_I64, five)], Some(TY_I64)).unwrap();
            b.unwind = 0;

            let zero = b.konst_new(TY_I64, 0);
            let ok_env = b.cmp_new(OP_ICMP_NE, TY_I64, p_env, zero);
            let ok_dso = b.cmp_new(OP_ICMP_NE, TY_I64, p_dso, zero);
            let ok_env64 = b.slot(TY_I64);
            b.op(OP_ZEXT, TY_I64, TY_I8 as u16, ok_env64, ok_env, 0);
            let ok_dso64 = b.slot(TY_I64);
            b.op(OP_ZEXT, TY_I64, TY_I8 as u16, ok_dso64, ok_dso, 0);

            let r1 = b.bin_new(OP_ADD, TY_I64, tb, got); // 106 + 23 = 129
            let r2 = b.bin_new(OP_ADD, TY_I64, r1, ok_env64); // 130
            let r3 = b.bin_new(OP_ADD, TY_I64, r2, ok_dso64); // 131
            b.ret_val(TY_I64, r3);

            b.place(lpad);
            let err = b.konst_new(TY_I64, 99);
            b.ret_val(TY_I64, err);
            b.finish();
        }

        let mut jit = JitImage::load(&m, JitConfig::default()).unwrap();
        assert!(jit.stats.registered_fdes >= 3, "expected >= 3 registered DWARF FDEs");
        // Direct run AND isolated fork run must both return 131!
        assert_eq!(jit.run(&["app"]).unwrap(), 131);
        assert_eq!(jit.run_isolated(&["app"]).unwrap(), 131);

        // Multi-threaded TLS isolation check: spawn 2 real OS threads calling `_tls_bump` directly!
        let bump_addr = jit.fn_addr(sym_hash("_tls_bump")).unwrap();
        let h1 = std::thread::spawn(move || {
            let f: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(bump_addr) };
            // First call on thread 1: (100 + 10) + (0 + 1) = 111
            // Second call on thread 1: (110 + 10) + (1 + 1) = 122
            (f(10), f(10))
        });
        let h2 = std::thread::spawn(move || {
            let f: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(bump_addr) };
            // Independent thread 2 TLS copy starts fresh at 100 & 0!
            // First call: (100 + 3) + (0 + 1) = 104; second call: (103 + 3) + (1 + 1) = 108
            (f(3), f(3))
        });
        assert_eq!(h1.join().unwrap(), (111, 122));
        assert_eq!(h2.join().unwrap(), (104, 108));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn jit_ns_get_argc_argv_matches_args_in_run_and_run_isolated() {
        // Verify macOS `_NSGetArgc()`/`_NSGetArgv()` (read by Rust `std::env::args()`) reflect `args` in both
        // direct `JitImage::run` (restoring host args on return) and forked `JitImage::run_isolated`.
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 8 }).unwrap();
        let main_id = m.declare_func();
        m.entry_func = main_id.0;
        m.names = vec!["_main".into()];
        let ns_argc = m.import("__NSGetArgc");
        let ns_argv = m.import("__NSGetArgv");

        let mut b = FuncBuilder::new(&mut m, main_id, 0);
        let p_argc = b.call_ext(ns_argc, &[], Some(TY_PTR)).unwrap();
        let p_argv = b.call_ext(ns_argv, &[], Some(TY_PTR)).unwrap();
        let argc = b.slot(TY_I32);
        b.load(TY_I32, argc, p_argc, 0);
        let argv = b.slot(TY_PTR);
        b.load(TY_PTR, argv, p_argv, 0);
        let arg0_ptr = b.slot(TY_PTR);
        b.load(TY_PTR, arg0_ptr, argv, 0);
        let arg0_b0 = b.slot(TY_I8);
        b.load(TY_I8, arg0_b0, arg0_ptr, 0);
        let arg0_i32 = b.slot(TY_I32);
        b.op(OP_ZEXT, TY_I32, TY_I8 as u16, arg0_i32, arg0_b0, 0);

        let one = b.konst_new(TY_I32, 1);
        let has_arg1 = b.cmp_new(OP_ICMP_SLT, TY_I32, one, argc);
        let bb_arg1 = b.new_block();
        let bb_no1 = b.new_block();
        let bb_done = b.new_block();
        let res = b.slot(TY_I32);
        b.jmp_nz(has_arg1, bb_arg1);
        b.br(bb_no1);

        b.place(bb_arg1);
        let arg1_ptr = b.slot(TY_PTR);
        b.load(TY_PTR, arg1_ptr, argv, 8);
        let arg1_b0 = b.slot(TY_I8);
        b.load(TY_I8, arg1_b0, arg1_ptr, 0);
        let arg1_i32 = b.slot(TY_I32);
        b.op(OP_ZEXT, TY_I32, TY_I8 as u16, arg1_i32, arg1_b0, 0);
        // Compute `(argc * 10) + (arg0[0] ^ arg1[0])`, guaranteed to fit in 0..255 exit status!
        let ten = b.konst_new(TY_I32, 10);
        let mul = b.bin_new(OP_MUL, TY_I32, argc, ten);
        let x = b.bin_new(OP_XOR, TY_I32, arg0_i32, arg1_i32);
        let sum = b.bin_new(OP_ADD, TY_I32, mul, x);
        b.copy(TY_I32, res, sum);
        b.br(bb_done);

        b.place(bb_no1);
        // When only `argv[0]` is present: `argc * 10 + (arg0[0] & 0x3F)`.
        let ten2 = b.konst_new(TY_I32, 10);
        let mul2 = b.bin_new(OP_MUL, TY_I32, argc, ten2);
        let mask = b.konst_new(TY_I32, 0x3F);
        let low = b.bin_new(OP_AND, TY_I32, arg0_i32, mask);
        let sum2 = b.bin_new(OP_ADD, TY_I32, mul2, low);
        b.copy(TY_I32, res, sum2);
        b.br(bb_done);

        b.place(bb_done);
        b.ret_val(TY_I32, res);
        b.finish();

        let host_argc_before = unsafe { *_NSGetArgc() };
        let host_argv_before = unsafe { *_NSGetArgv() };

        let mut jit = JitImage::load(&m, JitConfig::default()).unwrap();
        let expected_3 = 3 * 10 + ((b'p' ^ b'a') as i32); // 30 + 17 = 47
        assert_eq!(jit.run(&["prog", "arg1", "zeta"]).unwrap(), expected_3);
        // Host `_NSGetArgc`/`_NSGetArgv` must be restored cleanly after `jit.run`.
        assert_eq!(unsafe { *_NSGetArgc() }, host_argc_before);
        assert_eq!(unsafe { *_NSGetArgv() }, host_argv_before);

        assert_eq!(jit.run_isolated(&["prog", "arg1", "zeta"]).unwrap(), expected_3);
        // Default `argv[0] = "concorde_jit"` when `args` is empty.
        let expected_empty = 10 + ((b'c' & 0x3F) as i32); // 10 + 3 = 13
        assert_eq!(jit.run(&[]).unwrap(), expected_empty);
        assert_eq!(jit.run_isolated(&[]).unwrap(), expected_empty);
        assert_eq!(unsafe { *_NSGetArgc() }, host_argc_before);
        assert_eq!(unsafe { *_NSGetArgv() }, host_argv_before);
    }

    #[test]
    fn jit_patch_ir_fn_with_extra_rodata_executes_natively() {
        // Initial module has base `.rodata` containing `[7u8; 4]` (offset 0) and `_helper(x)` returning `x + base_ro[0]`.
        let ctx = MetalContext::host_only();
        let mut m0 = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 8 }).unwrap();
        let base_off = m0.add_rodata(&[7u8, 1, 2, 3], 4);
        let base_ro_len = m0.rodata.len() as u32;
        let main_id = m0.declare_func();
        let helper_id = m0.declare_func();
        m0.entry_func = main_id.0;
        m0.names = vec!["_main".into(), "_helper".into()];
        {
            let mut b = FuncBuilder::new(&mut m0, main_id, 0);
            let c10 = b.konst_new(TY_I64, 10);
            let r = b.call(helper_id, &[(TY_I64, c10)], Some(TY_I64)).unwrap();
            b.ret_val(TY_I64, r);
            b.finish();
        }
        {
            let mut b = FuncBuilder::new(&mut m0, helper_id, 0);
            let x = b.param(TY_I64, 0);
            let p_base = b.slot(TY_PTR);
            b.op(OP_GLOBALADDR, TY_PTR, 1, p_base, base_off, 0);
            let b0 = b.slot(TY_I8);
            b.load(TY_I8, b0, p_base, 0);
            let v0 = b.slot(TY_I64);
            b.op(OP_ZEXT, TY_I64, TY_I8 as u16, v0, b0, 0);
            let s = b.bin_new(OP_ADD, TY_I64, x, v0);
            b.ret_val(TY_I64, s);
            b.finish();
        }

        let mut jit = JitImage::load(&m0, JitConfig::default()).unwrap();
        assert_eq!(jit.run(&["app"]).unwrap(), 17);
        assert_eq!(jit.run_isolated(&["app"]).unwrap(), 17);

        // Patch `_helper(x)` to read BOTH original base `.rodata[0]` (7) AND brand-new `extra_rodata` (`b"OK"` -> 79+75)!
        let extra_ro = b"OK"; // 'O' = 79, 'K' = 75 -> 10 + 7 + 79 + 75 = 171
        let mut m1 = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 8 }).unwrap();
        let f1 = m1.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m1, f1, 0);
            let x = b.param(TY_I64, 0);
            let p_base = b.slot(TY_PTR);
            b.op(OP_GLOBALADDR, TY_PTR, 1, p_base, base_off, 0);
            let bb = b.slot(TY_I8);
            b.load(TY_I8, bb, p_base, 0);
            let vb = b.slot(TY_I64);
            b.op(OP_ZEXT, TY_I64, TY_I8 as u16, vb, bb, 0);

            let p_new = b.slot(TY_PTR);
            b.op(OP_GLOBALADDR, TY_PTR, 1, p_new, base_ro_len, 0);
            let bn0 = b.slot(TY_I8);
            b.load(TY_I8, bn0, p_new, 0);
            let bn1 = b.slot(TY_I8);
            b.load(TY_I8, bn1, p_new, 1);
            let vn0 = b.slot(TY_I64);
            b.op(OP_ZEXT, TY_I64, TY_I8 as u16, vn0, bn0, 0);
            let vn1 = b.slot(TY_I64);
            b.op(OP_ZEXT, TY_I64, TY_I8 as u16, vn1, bn1, 0);

            let s1 = b.bin_new(OP_ADD, TY_I64, x, vb);
            let s2 = b.bin_new(OP_ADD, TY_I64, s1, vn0);
            let s3 = b.bin_new(OP_ADD, TY_I64, s2, vn1);
            b.ret_val(TY_I64, s3);
            b.finish();
        }
        jit.patch_ir_fn_with_rodata(sym_hash("_helper"), m1.ops(), &[], &[], extra_ro, base_ro_len).unwrap();
        assert_eq!(jit.run(&["app"]).unwrap(), 171);
        assert_eq!(jit.run_isolated(&["app"]).unwrap(), 171);
    }

    #[test]
    fn jit_executes_op_simd64_neon_splat_cmpeq_cmplt_cmpge_exact() {
        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 8 }).unwrap();
        let f_main = m.declare_func();
        m.entry_func = f_main.0;
        let ctrl: u64 = u64::from_le_bytes([0x80, 0xFF, 0x00, 0x42, 0x7F, 0xFE, 0x42, 0x01]);
        let zero: u64 = 0;
        let want_splat: u64 = 0x4242_4242_4242_4242;
        let want_eq: u64 = u64::from_le_bytes([0x00, 0x00, 0x00, 0xFF, 0x00, 0x00, 0xFF, 0x00]);
        let want_lt0: u64 = u64::from_le_bytes([0xFF, 0xFF, 0x00, 0x00, 0x00, 0xFF, 0x00, 0x00]);
        let want_ge0: u64 = !want_lt0;
        {
            let mut b = FuncBuilder::new(&mut m, f_main, 0);
            let k_ctrl = b.konst_new(TY_I64, ctrl);
            let k_zero = b.konst_new(TY_I64, zero);
            let k_tag = b.konst_new(TY_I8, 0x42);

            let sp = b.slot(TY_I64);
            b.op(OP_SIMD64, TY_I64, 0, sp, k_tag, 0);
            let eq = b.slot(TY_I64);
            b.op(OP_SIMD64, TY_I64, 1, eq, k_ctrl, sp);
            let lt = b.slot(TY_I64);
            b.op(OP_SIMD64, TY_I64, 2, lt, k_ctrl, k_zero);
            let ge = b.slot(TY_I64);
            b.op(OP_SIMD64, TY_I64, 3, ge, k_ctrl, k_zero);

            let e0 = b.konst_new(TY_I64, want_splat);
            let e1 = b.konst_new(TY_I64, want_eq);
            let e2 = b.konst_new(TY_I64, want_lt0);
            let e3 = b.konst_new(TY_I64, want_ge0);
            let d0 = b.bin_new(OP_XOR, TY_I64, sp, e0);
            let d1 = b.bin_new(OP_XOR, TY_I64, eq, e1);
            let d2 = b.bin_new(OP_XOR, TY_I64, lt, e2);
            let d3 = b.bin_new(OP_XOR, TY_I64, ge, e3);
            let o01 = b.bin_new(OP_OR, TY_I64, d0, d1);
            let o23 = b.bin_new(OP_OR, TY_I64, d2, d3);
            let diff = b.bin_new(OP_OR, TY_I64, o01, o23);
            let z = b.konst_new(TY_I64, 0);
            let ok = b.cmp_new(OP_ICMP_EQ, TY_I64, diff, z);
            let ret = b.slot(TY_I64);
            b.op(OP_ZEXT, TY_I64, TY_I8 as u16, ret, ok, 0);
            b.ret_val(TY_I64, ret);
            b.finish();
        }
        let mut jit = JitImage::load(&m, JitConfig::default()).unwrap();
        assert_eq!(jit.run(&["simd64"]).unwrap(), 1);
    }
}
