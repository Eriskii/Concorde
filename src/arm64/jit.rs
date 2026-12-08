//! Apple Silicon macOS `MAP_JIT` native executable memory runner (`Arm64Jit`, runtime builtins, IO capture).

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::io::Write as _;

use super::enc;
use super::{Arm64Binary, Arm64FnEntry, RT_NUM_BUILTINS, RT_STUB_WORDS, rodata_word, rt_table_word};

// --- Apple Silicon macOS `MAP_JIT` Native Executable Memory Runner ---

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn pthread_jit_write_protect_np(enabled: libc::c_int);
    fn sys_icache_invalidate(start: *mut c_void, len: usize);
}

#[repr(C, align(16))]
struct JitJumpBuf {
    regs: [u64; 22],
}

thread_local! {
    static JIT_STDOUT_CAPTURE: RefCell<Option<String>> = const { RefCell::new(None) };
    static JIT_HEAP_ALLOCS: RefCell<HashSet<usize>> = RefCell::new(HashSet::new());
    static JIT_EXIT_CTX: Cell<(*const JitJumpBuf, *const c_void)> = const { Cell::new((std::ptr::null(), std::ptr::null())) };
}

fn jit_emit_output(bytes: &[u8]) {
    let captured = JIT_STDOUT_CAPTURE.with(|cell| {
        if let Some(ref mut buf) = *cell.borrow_mut() {
            buf.push_str(&String::from_utf8_lossy(bytes));
            true
        } else {
            false
        }
    });
    if !captured {
        let mut out = std::io::stdout().lock();
        let _ = out.write_all(bytes);
        let _ = out.flush();
    }
}

extern "C" fn jit_print_i64(val: i64) -> i64 {
    let s = format!("{}\n", val);
    jit_emit_output(s.as_bytes());
    0
}

extern "C" fn jit_write_i64(val: i64) -> i64 {
    let s = format!("{}", val);
    jit_emit_output(s.as_bytes());
    0
}

extern "C" fn jit_write_u64(val: i64) -> i64 {
    let s = format!("{}", val as u64);
    jit_emit_output(s.as_bytes());
    0
}

extern "C" fn jit_write_str(ptr: i64, len: i64) -> i64 {
    if ptr == 0 || len <= 0 {
        return 0;
    }
    let n = len as usize;
    let bytes = unsafe { std::slice::from_raw_parts(ptr as *const u8, n) };
    jit_emit_output(bytes);
    n as i64
}

extern "C" fn jit_write_nl() -> i64 {
    jit_emit_output(b"\n");
    0
}

extern "C" fn jit_alloc(bytes: i64) -> i64 {
    let size = (bytes.max(0) as usize).max(16);
    let p = unsafe { libc::calloc(1, size) };
    if p.is_null() {
        return 0;
    }
    let addr = p as usize;
    JIT_HEAP_ALLOCS.with(|set| {
        set.borrow_mut().insert(addr);
    });
    addr as i64
}

extern "C" fn jit_realloc(old_ptr: i64, old_bytes: i64, new_bytes: i64) -> i64 {
    let new_size = (new_bytes.max(0) as usize).max(16);
    let new_p = unsafe { libc::calloc(1, new_size) };
    if new_p.is_null() {
        return 0;
    }
    let copy_len = (old_bytes.max(0) as usize).min(new_size);
    if old_ptr != 0 && copy_len > 0 {
        unsafe {
            std::ptr::copy_nonoverlapping(old_ptr as *const u8, new_p as *mut u8, copy_len);
        }
    }
    if old_ptr != 0 {
        let old_addr = old_ptr as usize;
        let owned = JIT_HEAP_ALLOCS.with(|set| set.borrow_mut().remove(&old_addr));
        if owned {
            unsafe { libc::free(old_ptr as *mut c_void) };
        }
    }
    let new_addr = new_p as usize;
    JIT_HEAP_ALLOCS.with(|set| {
        set.borrow_mut().insert(new_addr);
    });
    new_addr as i64
}

extern "C" fn jit_dealloc(ptr: i64) -> i64 {
    if ptr != 0 {
        let addr = ptr as usize;
        let owned = JIT_HEAP_ALLOCS.with(|set| set.borrow_mut().remove(&addr));
        if owned {
            unsafe { libc::free(ptr as *mut c_void) };
        }
    }
    0
}

extern "C" fn jit_exit(code: i64) -> i64 {
    let (jbuf, longjmp_addr) = JIT_EXIT_CTX.with(|c| c.get());
    if !jbuf.is_null() && !longjmp_addr.is_null() {
        let f: extern "C" fn(*const JitJumpBuf, i64) -> ! = unsafe { std::mem::transmute(longjmp_addr) };
        f(jbuf, code);
    }
    unsafe { libc::_exit(code as i32) };
}

fn jit_builtin_ptrs() -> [u64; RT_NUM_BUILTINS as usize] {
    [
        jit_print_i64 as *const () as usize as u64,
        jit_write_i64 as *const () as usize as u64,
        jit_write_str as *const () as usize as u64,
        jit_write_nl as *const () as usize as u64,
        jit_alloc as *const () as usize as u64,
        jit_realloc as *const () as usize as u64,
        jit_dealloc as *const () as usize as u64,
        jit_exit as *const () as usize as u64,
        jit_write_u64 as *const () as usize as u64,
    ]
}

/// Emit AArch64 `jit_trampoline(x0=fn_ptr, x1=args8_ptr, x2=jbuf_ptr) -> i64`
/// followed immediately by `jit_longjmp(x0=jbuf_ptr, x1=code) -> !`.
/// Returns `(words, longjmp_word_offset)`.
fn build_jit_trampoline_words() -> (Vec<u32>, usize) {
    let mut w = Vec::with_capacity(40);
    // jit_trampoline: save x19..x30, sp, d8..d15 into [x2]
    w.push(enc::stp_off(19, 20, 2, 0));
    w.push(enc::stp_off(21, 22, 2, 2));
    w.push(enc::stp_off(23, 24, 2, 4));
    w.push(enc::stp_off(25, 26, 2, 6));
    w.push(enc::stp_off(27, 28, 2, 8));
    w.push(enc::stp_off(29, 30, 2, 10));
    w.push(enc::mov_sp(9, 31));
    w.push(enc::str_uoff(9, 2, 12));
    w.push(enc::stp_d_off(8, 9, 2, 14));
    w.push(enc::stp_d_off(10, 11, 2, 16));
    w.push(enc::stp_d_off(12, 13, 2, 18));
    w.push(enc::stp_d_off(14, 15, 2, 20));
    w.push(enc::mov_reg(19, 2)); // x19 = jbuf_ptr (callee-saved)
    w.push(enc::mov_reg(16, 0)); // x16 = target fn_ptr
    w.push(enc::mov_reg(9, 1)); // x9  = args8_ptr
    w.push(enc::ldp_off(0, 1, 9, 0));
    w.push(enc::ldp_off(2, 3, 9, 2));
    w.push(enc::ldp_off(4, 5, 9, 4));
    w.push(enc::ldp_off(6, 7, 9, 6));
    w.push(enc::blr(16));
    w.push(enc::ldr_uoff(30, 19, 11));
    w.push(enc::ldr_uoff(19, 19, 0));
    w.push(enc::ret());

    let longjmp_word_off = w.len();
    // jit_longjmp(x0=jbuf_ptr, x1=code) -> !
    w.push(enc::mov_reg(16, 0));
    w.push(enc::mov_reg(0, 1));
    w.push(enc::ldp_off(19, 20, 16, 0));
    w.push(enc::ldp_off(21, 22, 16, 2));
    w.push(enc::ldp_off(23, 24, 16, 4));
    w.push(enc::ldp_off(25, 26, 16, 6));
    w.push(enc::ldp_off(27, 28, 16, 8));
    w.push(enc::ldp_off(29, 30, 16, 10));
    w.push(enc::ldr_uoff(9, 16, 12));
    w.push(enc::mov_sp(31, 9));
    w.push(enc::ldp_d_off(8, 9, 16, 14));
    w.push(enc::ldp_d_off(10, 11, 16, 16));
    w.push(enc::ldp_d_off(12, 13, 16, 18));
    w.push(enc::ldp_d_off(14, 15, 16, 20));
    w.push(enc::ret());
    (w, longjmp_word_off)
}

struct JitExitGuard {
    prev: (*const JitJumpBuf, *const c_void),
}

impl JitExitGuard {
    fn push(jbuf: *const JitJumpBuf, longjmp: *const c_void) -> Self {
        let prev = JIT_EXIT_CTX.with(|c| c.replace((jbuf, longjmp)));
        Self { prev }
    }
}

impl Drop for JitExitGuard {
    fn drop(&mut self) {
        JIT_EXIT_CTX.with(|c| c.set(self.prev));
    }
}

struct JitCaptureGuard {
    prev: Option<String>,
}

impl JitCaptureGuard {
    fn begin() -> Self {
        let prev = JIT_STDOUT_CAPTURE.with(|cell| cell.borrow_mut().replace(String::new()));
        Self { prev }
    }

    fn finish(mut self) -> String {
        let prev = self.prev.take();
        let captured = JIT_STDOUT_CAPTURE.with(|cell| {
            let mut slot = cell.borrow_mut();
            let out = slot.take().unwrap_or_default();
            *slot = prev;
            out
        });
        std::mem::forget(self);
        captured
    }
}

impl Drop for JitCaptureGuard {
    fn drop(&mut self) {
        let prev = self.prev.take();
        JIT_STDOUT_CAPTURE.with(|cell| {
            *cell.borrow_mut() = prev;
        });
    }
}

/// Native Apple Silicon `MAP_JIT` executable code region with direct Rust-to-ARM64 FFI dispatch,
/// 8-entry runtime builtin stub table, read-only data section, and clean `BUILTIN_EXIT` capture.
pub struct Arm64Jit {
    ptr: *mut c_void,
    map_len: usize,
    code_bytes: usize,
    trampoline_off: usize,
    longjmp_off: usize,
    functions: HashMap<String, Arm64FnEntry>,
}

// Immutable executable machine code once mapped; freed exclusively on Drop.
unsafe impl Send for Arm64Jit {}
unsafe impl Sync for Arm64Jit {}

impl Arm64Jit {
    /// Map a compiled `Arm64Binary` (code + runtime builtin stubs + rodata) into `MAP_JIT` memory.
    pub fn from_binary(bin: &Arm64Binary) -> Result<Self, String> {
        Self::from_words_and_rodata(&bin.words, &bin.rodata, bin.functions.clone())
    }

    /// Allocate `MAP_JIT` executable memory on Apple Silicon for raw AArch64 words (empty rodata).
    pub fn from_words(words: &[u32], functions: HashMap<String, Arm64FnEntry>) -> Result<Self, String> {
        Self::from_words_and_rodata(words, &[], functions)
    }

    /// Allocate `MAP_JIT` executable memory containing `[user code][pad][8 builtin stubs][rodata][trampoline]`.
    pub fn from_words_and_rodata(
        words: &[u32],
        rodata: &[u8],
        functions: HashMap<String, Arm64FnEntry>,
    ) -> Result<Self, String> {
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            let _ = (words, rodata, functions);
            return Err("Arm64Jit requires macOS on Apple Silicon (aarch64)".to_string());
        }

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            if words.is_empty() {
                return Ok(Self {
                    ptr: std::ptr::null_mut(),
                    map_len: 0,
                    code_bytes: 0,
                    trampoline_off: 0,
                    longjmp_off: 0,
                    functions,
                });
            }

            let user_words = words.len();
            let code_bytes = user_words * std::mem::size_of::<u32>();
            let stub_start_word = rt_table_word(user_words as u32) as usize;
            let rodata_start_byte = (rodata_word(user_words as u32) as usize) * 4;
            let rodata_end_byte = rodata_start_byte + rodata.len();
            let trampoline_off = (rodata_end_byte + 15) & !15;
            let (tramp_words, longjmp_word_off) = build_jit_trampoline_words();
            let longjmp_off = trampoline_off + longjmp_word_off * 4;
            let total_bytes = trampoline_off + tramp_words.len() * 4;

            // Assemble contiguous image buffer: [user words][NOP pad][8 stubs][rodata][pad][trampoline].
            let mut image = vec![0u8; total_bytes];
            for (i, &w) in words.iter().enumerate() {
                image[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            for i in user_words..stub_start_word {
                image[i * 4..i * 4 + 4].copy_from_slice(&enc::nop().to_le_bytes());
            }
            let builtin_ptrs = jit_builtin_ptrs();
            for (id, &fn_addr) in builtin_ptrs.iter().enumerate() {
                let base = (stub_start_word + id * (RT_STUB_WORDS as usize)) * 4;
                let stub = [
                    enc::ldr_lit(16, 2), // LDR x16, #8
                    enc::br(16),         // BR x16
                    (fn_addr & 0xFFFF_FFFF) as u32,
                    (fn_addr >> 32) as u32,
                ];
                for (k, &sw) in stub.iter().enumerate() {
                    image[base + k * 4..base + k * 4 + 4].copy_from_slice(&sw.to_le_bytes());
                }
            }
            if !rodata.is_empty() {
                image[rodata_start_byte..rodata_end_byte].copy_from_slice(rodata);
            }
            for (i, &tw) in tramp_words.iter().enumerate() {
                let off = trampoline_off + i * 4;
                image[off..off + 4].copy_from_slice(&tw.to_le_bytes());
            }

            let raw_ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
            let page_size = if raw_ps > 0 { raw_ps as usize } else { 16384 };
            let map_len = total_bytes.div_ceil(page_size) * page_size;

            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    map_len,
                    libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
                    libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_JIT,
                    -1,
                    0,
                )
            };
            if ptr == libc::MAP_FAILED || ptr.is_null() {
                return Err(format!("mmap(MAP_JIT, {} bytes) failed: {}", map_len, std::io::Error::last_os_error()));
            }

            // Switch thread JIT protection to RW-, copy image, restore R-X, and invalidate L1 icache.
            unsafe {
                pthread_jit_write_protect_np(0);
                std::ptr::copy_nonoverlapping(image.as_ptr(), ptr as *mut u8, total_bytes);
                pthread_jit_write_protect_np(1);
                sys_icache_invalidate(ptr, total_bytes);
            }

            Ok(Self { ptr, map_len, code_bytes, trampoline_off, longjmp_off, functions })
        }
    }

    pub fn fn_entry(&self, fn_name: &str) -> Option<&Arm64FnEntry> {
        self.functions.get(fn_name)
    }

    pub fn code_bytes(&self) -> usize {
        self.code_bytes
    }

    fn invoke_raw(&self, fn_name: &str, args: &[i64]) -> Result<i64, String> {
        let entry = self
            .functions
            .get(fn_name)
            .ok_or_else(|| format!("Function '{}' not found in ARM64 JIT binary", fn_name))?;
        if args.len() != entry.param_count as usize {
            return Err(format!("Function '{}' expects {} args, got {}", fn_name, entry.param_count, args.len()));
        }
        if args.len() > 8 {
            return Err(format!("Arm64Jit::call supports 0..=8 i64 arguments (got {} for '{}')", args.len(), fn_name));
        }
        if self.ptr.is_null() || entry.byte_offset >= self.code_bytes || (entry.byte_offset & 3) != 0 {
            return Err(format!(
                "Invalid ARM64 entry byte_offset {} for '{}' (code_bytes={})",
                entry.byte_offset, fn_name, self.code_bytes
            ));
        }

        let mut args8 = [0i64; 8];
        args8[..args.len()].copy_from_slice(args);
        let mut jbuf = JitJumpBuf { regs: [0u64; 22] };

        let fn_ptr = unsafe { (self.ptr as *const u8).add(entry.byte_offset) as *const c_void };
        let tramp_ptr = unsafe { (self.ptr as *const u8).add(self.trampoline_off) as *const c_void };
        let longjmp_ptr = unsafe { (self.ptr as *const u8).add(self.longjmp_off) as *const c_void };

        let _exit_guard = JitExitGuard::push(&jbuf as *const JitJumpBuf, longjmp_ptr);
        let tramp: extern "C" fn(*const c_void, *const i64, *mut JitJumpBuf) -> i64 =
            unsafe { std::mem::transmute(tramp_ptr) };
        Ok(tramp(fn_ptr, args8.as_ptr(), &mut jbuf as *mut JitJumpBuf))
    }

    /// Invoke a compiled native ARM64 function directly via Darwin AAPCS64 (`0..=8` `i64` args).
    pub fn call(&self, fn_name: &str, args: &[i64]) -> Result<i64, String> {
        self.invoke_raw(fn_name, args)
    }

    /// Invoke a compiled native ARM64 function while capturing all stdout produced by
    /// `BUILTIN_PRINT_I64`, `BUILTIN_WRITE_I64`, `BUILTIN_WRITE_STR`, and `BUILTIN_WRITE_NL`.
    pub fn call_with_io(&self, fn_name: &str, args: &[i64]) -> Result<(i64, String), String> {
        let capture = JitCaptureGuard::begin();
        let ret = self.invoke_raw(fn_name, args)?;
        let stdout = capture.finish();
        Ok((ret, stdout))
    }
}

impl Drop for Arm64Jit {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.map_len > 0 {
            unsafe {
                libc::munmap(self.ptr, self.map_len);
            }
            self.ptr = std::ptr::null_mut();
            self.map_len = 0;
        }
    }
}
