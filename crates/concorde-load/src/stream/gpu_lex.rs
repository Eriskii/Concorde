//! Co-processed GPU + CPU file lexing for the streaming loader.
//!
//! Once `concorde_gpu::boot::is_ready()` reports that `MTLDevice` is warm (and `Capabilities::global().has_gpu()` is
//! true and `CONCORDE_LOAD_LEX != "cpu"`), large files (`>= GPU_LEX_MIN_BYTES`) are offloaded to a dedicated lazy GPU
//! lexer thread while CPU workers concurrently read, lex, and parse smaller files. Initialization happens asynchronously
//! in the background so the first file never stalls waiting for shader compilation, and a non-blocking `busy` flag
//! sends concurrent large files straight to `CpuLexer` instead of queueing.
//!
//! Symbol IDs and token columns are mapped back into the owning worker's `SymTab` using the exact global byte offsets
//! of each symbol's first occurrence, keeping `Loaded` bit-for-bit identical to pure CPU lexing.

use concorde_gpu::MetalContext;
use concorde_lex::TokenKind;
use concorde_lex::cpu::stream::{LOCAL_TAG, TokenOut, Worker as LexWorker};
use concorde_lex::sym::FIRST_DYNAMIC;
use concorde_lex::token::NO_SYM;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, mpsc};

/// Minimum file size in bytes to offload to the Metal GPU lexer.
pub const GPU_LEX_MIN_BYTES: usize = 64 << 10;

static GPU_FILES_LEXED: AtomicUsize = AtomicUsize::new(0);
static GPU_LEX: OnceLock<GpuLexClient> = OnceLock::new();
/// Set by [`warm_gpu_lexer`] (tests/benchmarks) so GPU co-lexing is opt-in unless `CONCORDE_LOAD_LEX=gpu` is set.
static EXPLICIT_WARM: AtomicBool = AtomicBool::new(false);

/// Number of files lexed on the Metal GPU path in this process (for diagnostics and tests).
pub fn gpu_lex_files_count() -> usize {
    GPU_FILES_LEXED.load(Ordering::Relaxed)
}

fn enabled() -> bool {
    if !concorde_cpu::Capabilities::global().has_gpu() || !concorde_gpu::boot::is_ready() {
        return false;
    }
    match std::env::var_os("CONCORDE_LOAD_LEX").as_deref().and_then(|s| s.to_str()) {
        Some("gpu") => true,
        Some("cpu") => false,
        _ => EXPLICIT_WARM.load(Ordering::Acquire),
    }
}

struct GpuFileTokens {
    kind: Vec<u8>,
    flags: Vec<u8>,
    lo: Vec<u32>,
    hi: Vec<u32>,
    aux: Vec<u32>,
    sym_lo: Vec<u32>,
    sym_hi: Vec<u32>,
}

struct Req {
    /// Pointer to the start of the file slice (immutable and alive while the caller blocks on `reply`).
    src_ptr: usize,
    size: usize,
    reply: mpsc::SyncSender<Result<GpuFileTokens, String>>,
}

struct InitSignal {
    done: Mutex<bool>,
    cv: Condvar,
}

struct GpuLexClient {
    ready: Arc<AtomicBool>,
    failed: Arc<AtomicBool>,
    init: Arc<InitSignal>,
    busy: AtomicBool,
    tx: mpsc::SyncSender<Req>,
}

impl GpuLexClient {
    fn spawn() -> Self {
        let ready = Arc::new(AtomicBool::new(false));
        let failed = Arc::new(AtomicBool::new(false));
        let init = Arc::new(InitSignal { done: Mutex::new(false), cv: Condvar::new() });
        let (tx, rx) = mpsc::sync_channel::<Req>(1);
        let (r, f, sig) = (ready.clone(), failed.clone(), init.clone());
        let spawned = std::thread::Builder::new().name("concorde-load-gpu".into()).spawn(move || {
            let pair = MetalContext::empty().and_then(|mut ctx| {
                let lexer = concorde_lex::Lexer::new(&mut ctx)?;
                Ok((ctx, lexer))
            });
            let (ctx, lexer) = match pair {
                Ok(p) => {
                    r.store(true, Ordering::Release);
                    *sig.done.lock().unwrap() = true;
                    sig.cv.notify_all();
                    p
                }
                Err(_) => {
                    f.store(true, Ordering::Release);
                    *sig.done.lock().unwrap() = true;
                    sig.cv.notify_all();
                    return;
                }
            };
            while let Ok(req) = rx.recv() {
                // SAFETY: caller blocks synchronously on `req.reply`, keeping the source slice alive and immutable.
                let slice = unsafe { std::slice::from_raw_parts(req.src_ptr as *const u8, req.size) };
                let res = (|| -> Result<GpuFileTokens, String> {
                    let buf = ctx.upload_slice(slice)?;
                    let (out, _) = lexer.lex_blocking(&ctx, &buf, &[0, req.size as u32])?;
                    let n = out.token_count();
                    let ns = out.symbol_count();
                    Ok(GpuFileTokens {
                        kind: out.kind.as_slice()[..n].to_vec(),
                        flags: out.flags.as_slice()[..n].to_vec(),
                        lo: out.lo.as_slice()[..n].to_vec(),
                        hi: out.hi.as_slice()[..n].to_vec(),
                        aux: out.aux.as_slice()[..n].to_vec(),
                        sym_lo: out.sym_lo.as_slice()[..ns].to_vec(),
                        sym_hi: out.sym_hi.as_slice()[..ns].to_vec(),
                    })
                })();
                let _ = req.reply.send(res);
            }
        });
        if spawned.is_err() {
            failed.store(true, Ordering::Release);
            *init.done.lock().unwrap() = true;
            init.cv.notify_all();
        }
        Self { ready, failed, init, busy: AtomicBool::new(false), tx }
    }
}

struct BusyGuard<'a>(&'a AtomicBool);
impl Drop for BusyGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Kicks off background initialization of the GPU co-lexer thread without blocking when a Metal GPU is available and
/// device boot is ready (no-op otherwise). Safe to call at the start of a front-end run so large files can offload to
/// the GPU as soon as they are read.
pub fn prewarm_gpu_lexer() {
    if enabled() {
        let _ = GPU_LEX.get_or_init(GpuLexClient::spawn);
    }
}

/// Ensures the background GPU co-lexer thread is initialized and waits until it is ready (or failed). Intended for
/// tests and benchmarks; normal loads warm up asynchronously without blocking.
pub fn warm_gpu_lexer() -> bool {
    if !concorde_cpu::Capabilities::global().has_gpu()
        || !concorde_gpu::boot::is_ready()
        || std::env::var_os("CONCORDE_LOAD_LEX").as_deref() == Some(std::ffi::OsStr::new("cpu"))
    {
        return false;
    }
    EXPLICIT_WARM.store(true, Ordering::Release);
    let client = GPU_LEX.get_or_init(GpuLexClient::spawn);
    let mut done = client.init.done.lock().unwrap();
    while !*done {
        done = client.init.cv.wait(done).unwrap();
    }
    client.ready.load(Ordering::Acquire) && !client.failed.load(Ordering::Acquire)
}

#[inline(always)]
fn has_sym(k: u8, a: u32) -> bool {
    k == TokenKind::Ident as u8
        || k == TokenKind::Lifetime as u8
        || ((TokenKind::LitInt as u8..=TokenKind::LitRawCStr as u8).contains(&k) && a != NO_SYM)
}

/// Attempts to lex `src[off..off + size]` on the Metal GPU into `out`, interning its distinct symbols into `lexw.tab`
/// with their exact global byte offsets. Returns `None` immediately (without blocking) if the GPU lexer is disabled,
/// not yet ready, busy with another file, or encounters an error.
pub(super) fn try_lex_into(
    lexw: &mut LexWorker,
    src: &[u8],
    off: usize,
    size: usize,
    out: &mut TokenOut,
) -> Option<usize> {
    if size < GPU_LEX_MIN_BYTES || !enabled() {
        return None;
    }
    let client = GPU_LEX.get_or_init(GpuLexClient::spawn);
    if !client.ready.load(Ordering::Acquire) {
        return None;
    }
    if client.busy.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() {
        return None;
    }
    let _busy = BusyGuard(&client.busy);
    let (reply_tx, reply_rx) = mpsc::sync_channel(1);
    let src_ptr = unsafe { src.as_ptr().add(off) } as usize;
    if client.tx.send(Req { src_ptr, size, reply: reply_tx }).is_err() {
        return None;
    }
    let gpu = reply_rx.recv().ok()?.ok()?;
    let n = gpu.kind.len();
    if n > size + 1 {
        return None;
    }
    GPU_FILES_LEXED.fetch_add(1, Ordering::Relaxed);
    let ns = gpu.sym_lo.len();
    let first = FIRST_DYNAMIC as usize;
    let mut sym_map = vec![0u32; ns];
    for id in 0..first.min(ns) {
        sym_map[id] = id as u32;
        let slo = gpu.sym_lo[id];
        if slo != u32::MAX {
            let slen = (gpu.sym_hi[id] - slo) as usize;
            let _ = lexw.tab.intern(src, off + slo as usize, slen);
        }
    }
    for id in first..ns {
        let slo = gpu.sym_lo[id];
        let slen = (gpu.sym_hi[id] - slo) as usize;
        let local = lexw.tab.intern(src, off + slo as usize, slen);
        sym_map[id] = if local >= FIRST_DYNAMIC { local | LOCAL_TAG } else { local };
    }
    let off32 = off as u32;
    // SAFETY: `out` buffers have room for `size + 1 >= n` tokens and are owned exclusively by this worker.
    unsafe {
        std::ptr::copy_nonoverlapping(gpu.kind.as_ptr(), out.kind, n);
        std::ptr::copy_nonoverlapping(gpu.flags.as_ptr(), out.flags, n);
        for i in 0..n {
            *out.lo.add(i) = gpu.lo[i] + off32;
            *out.hi.add(i) = gpu.hi[i] + off32;
            let k = gpu.kind[i];
            let a = gpu.aux[i];
            *out.aux.add(i) = if has_sym(k, a) { sym_map[a as usize] } else { a };
        }
    }
    out.n = n;
    Some(n)
}
