//! The CPU twin of the whole back end: the same stages as the GPU path (measure, scan, layout, image patch/copy,
//! emit, code-signature hashing) in Rust on `concorde-cpu`'s pool, producing byte-identical executables.
//!
//! It is the proof object for the Metal kernels (Rule 0 in `docs/ARCHITECTURE.md`: no kernel changes without a twin),
//! the fallback while the GPU boots, and for small programs it is faster than the GPU path.
//! Files: `tables` (prelude), `emit` (cg_emit), `link` (layout/image), `sha`, `reloc` (rebase fixups).

use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::time::Instant;

use concorde_cpu::{Pool, shared_pool};

use crate::ir::{FAR_CALL_WORDS, ModuleBuf, is_fallthrough_br, is_near_call, safe_far_reach, with_far_call, with_short_branch};
use crate::macho::{Shape, build_image_with_far};
use crate::opcodes::*;
use crate::strip::Funcs;

pub(crate) mod emit;
pub(crate) mod link;
pub(crate) mod reloc;
mod sha;
pub(crate) mod tables;

pub use sha::sha256;
use tables::Tables;

/// Finds ops that have no stencil, before code generation: a frontend can then replace the function that contains one
/// instead of failing the whole build at emit time.
pub struct StencilCheck {
    t: Tables,
    x86: Option<&'static crate::x86::table::X86Tables>,
}

impl Default for StencilCheck {
    fn default() -> Self {
        Self::new()
    }
}

impl StencilCheck {
    pub fn new() -> Self {
        StencilCheck { t: Tables::new(), x86: None }
    }

    /// Construct a `StencilCheck` for either `x86_64` (`is_x86 == true`) or `aarch64` (`is_x86 == false`).
    pub fn for_arch(is_x86: bool) -> Self {
        StencilCheck { t: Tables::new(), x86: is_x86.then(|| crate::x86::table::X86Tables::global()) }
    }

    /// Instruction words the back end emits for `op` (upper bound including register-cache mirror when active; 0 for
    /// an op without a stencil).
    #[inline]
    pub fn op_words(&self, op: &crate::ir::Op) -> u32 {
        if let Some(xt) = self.x86 {
            return crate::x86::emit::measure_op(xt, op).div_ceil(4);
        }
        self.t.op_words(op)
            + u32::from(((op.flags >> FLAG_FD_SHIFT) & 7) != 0 && (op.flags & FLAG_REG_ONLY_D) == 0)
    }

    /// Index of the first op in `ops` with no stencil (`Const`, `CopyN` and `Memcpy` are emitted without one on ARM64,
    /// and `ModuleBuf::clear_nonnull` makes additions of type `Ptr` plain ones before).
    pub fn first_missing(&self, ops: &[crate::ir::Op]) -> Option<usize> {
        if let Some(xt) = self.x86 {
            let missing = |op: &crate::ir::Op| xt.stencil_id(op) == crate::x86::table::X86_NO_STENCIL;
            return ops.iter().position(|op| missing(op) && op.step_as_plain().is_none_or(|p| missing(&p)));
        }
        let missing = |op: &crate::ir::Op| {
            !matches!(op.code, OP_CONST | OP_COPYN | OP_MEMCPY | OP_RAW_A64)
                && self.t.stencil_id(op) == tables::NO_STENCIL
        };
        ops.iter().position(|op| missing(op) && op.step_as_plain().is_none_or(|p| missing(&p)))
    }
}

#[derive(Default, Debug, Clone)]
pub struct CpuTimes {
    /// Finding what the image keeps (`CpuBackend::dead_strip`).
    pub strip_ms: f64,
    pub image_ms: f64,
    pub measure_scan_ms: f64,
    pub layout_image_ms: f64,
    pub emit_ms: f64,
    pub sha_ms: f64,
    pub write_ms: f64,
    pub total_ms: f64,
    pub file_bytes: usize,
    pub text_bytes: usize,
    /// Functions, and those the image keeps.
    pub funcs: usize,
    pub kept_funcs: usize,
    /// Ops the back end could not emit in functions the image leaves out (op index, reason), in op order: the image does
    /// not need them, so it was written; the caller deals with their functions as with any it rejects.
    pub dead_rejects: Vec<(u32, &'static str)>,
}

/// The produced executable (word buffer, so the stages can write words directly).
pub struct CpuImage {
    pub(crate) words: Vec<u32>,
    pub(crate) len: usize,
}

impl CpuImage {
    pub fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.words.as_ptr() as *const u8, self.len) }
    }
}

/// Where the executable goes: memory (`CpuImage`), or the output file (written from memory on the pool's threads).
pub(crate) enum Sink<'p> {
    Memory,
    File(&'p Path),
}

/// Writes `bytes` to a new file at `path` (mode 0755). Small files (`<= 4 MiB`) use a single sequential `write_all`
/// (avoiding an extra `ftruncate` syscall and pool-thread wakeup on a single APFS vnode); larger files write 1 MiB
/// pieces in parallel on `pool`.
pub(crate) fn write_file(pool: &Pool, path: &Path, bytes: &[u8]) -> Result<(), String> {
    use std::io::Write;
    use std::os::unix::fs::FileExt;
    // A new file every time: the kernel caches code-signature state per vnode.
    let _ = std::fs::remove_file(path);
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o755)
        .open(path)
        .map_err(|e| format!("create {}: {e}", path.display()))?;
    const PAR_MIN: usize = 4 << 20;
    if bytes.len() <= PAR_MIN || pool.threads() == 1 {
        return f.write_all(bytes).map_err(|e| format!("write {}: {e}", path.display()));
    }
    f.set_len(bytes.len() as u64).map_err(|e| format!("resize {}: {e}", path.display()))?;
    const PIECE: usize = 1 << 20;
    let err = std::sync::Mutex::new(None);
    par_chunks(pool, bytes.len().div_ceil(PIECE), 1, &|lo, hi| {
        for k in lo..hi {
            let at = k * PIECE;
            if let Err(e) = f.write_all_at(&bytes[at..(at + PIECE).min(bytes.len())], at as u64) {
                *err.lock().unwrap() = Some(format!("write {}: {e}", path.display()));
            }
        }
    });
    err.into_inner().unwrap().map_or(Ok(()), Err)
}

/// `&ModuleBuf` for a thread that only reads its CPU-side memory (the Metal buffers are not touched by the GPU here).
#[derive(Clone, Copy)]
struct ModRef<'a>(&'a ModuleBuf);
// SAFETY: see `ModRef`.
unsafe impl Send for ModRef<'_> {}
unsafe impl Sync for ModRef<'_> {}

pub const NO_STENCIL_MSG: &str = "no stencil for (opcode, type, variant)";
/// An op names a block or function that does not exist (`cg_emit`'s third status word).
pub const BAD_ID_MSG: &str = "names a block or function that does not exist";
pub const NO_FIT_MSG: &str = "value does not fit its field";
const OUT_MSG: &str = "names a block of another function";

/// Why the CPU back end failed.
#[derive(Debug)]
pub enum CompileError {
    /// Every op it could not emit (op index, reason), in op order.
    Ops(Vec<(u32, &'static str)>),
    Other(String),
}

impl CompileError {
    /// The message the GPU back end gives for the same ops: the last op naming a block or function that does not exist,
    /// else the last op without a stencil, else the last op whose value does not fit.
    pub fn message(&self, m: &ModuleBuf) -> String {
        match self {
            CompileError::Other(e) => e.clone(),
            CompileError::Ops(v) => {
                let pick = |why: &str| v.iter().filter(|x| x.1 == why).map(|x| x.0).max();
                let (i, why) = match (pick(BAD_ID_MSG), pick(NO_STENCIL_MSG), pick(NO_FIT_MSG)) {
                    (Some(i), ..) => (i, BAD_ID_MSG),
                    (None, Some(i), _) => (i, NO_STENCIL_MSG),
                    (None, None, Some(i)) => (i, NO_FIT_MSG),
                    _ => (pick(OUT_MSG).unwrap_or(0), OUT_MSG),
                };
                format!("codegen error at op {i} ({:?}): {why}", m.ops()[i as usize])
            }
        }
    }
}

pub struct CpuBackend {
    pub(crate) tables: Tables,
    pub(crate) pool: &'static Pool,
    pub(crate) strip: bool,
    pub(crate) far_threshold: u32,
}

impl Default for CpuBackend {
    fn default() -> Self {
        Self::new()
    }
}

/// `kept_off` for the emit's threads (each writes its own functions' ops).
#[derive(Clone, Copy)]
struct KeptOff(*mut std::mem::MaybeUninit<u32>);
unsafe impl Send for KeptOff {}
unsafe impl Sync for KeptOff {}
impl KeptOff {
    fn p(self) -> *mut std::mem::MaybeUninit<u32> {
        self.0
    }
}

/// Raw pointer shared by the workers of one job; each writes a disjoint range.
#[derive(Clone, Copy)]
struct Shared(*mut u32);
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}
impl Shared {
    fn p(self) -> *mut u32 {
        self.0
    }
}

/// Run `f(lo, hi)` over `0..n` in chunks of `chunk`, distributed dynamically over the pool via `run_claimed` (so short
/// or oversubscribed jobs return as soon as the caller + active workers drain the queue without waiting for sleeping
/// workers to wake up).
pub(crate) fn par_chunks(pool: &Pool, n: usize, chunk: usize, f: &(dyn Fn(usize, usize) + Sync)) {
    if n <= chunk || pool.threads() == 1 {
        f(0, n);
        return;
    }
    let next = AtomicUsize::new(0);
    pool.run_claimed(&|_| {
        loop {
            let lo = next.fetch_add(chunk, Ordering::Relaxed);
            if lo >= n {
                break;
            }
            f(lo, (lo + chunk).min(n));
        }
    });
}

/// The block `op` names (a branch target or a landing pad), if any.
#[inline]
pub(crate) fn named_block(op: &crate::ir::Op) -> Option<u32> {
    match op.code {
        OP_BR => Some(op.a),
        OP_JMPNZ | OP_JMPZ | OP_BR_OVF => Some(op.b),
        OP_JMP_EQ..=OP_JMP_SLE => Some(op.d),
        OP_CALL | OP_CALLIND | OP_CALLEXT if op.b & !crate::ir::LPAD_CATCH != 0 => {
            Some((op.b & !crate::ir::LPAD_CATCH) - 1)
        }
        _ => None,
    }
}

/// Where `place_by_function` put the functions of a stripped image: each function's first word (kept ones one after
/// the other in the image, the others where they would be with every function kept), the first word of each function
/// id (`EmitCtx::func_off`), and the ops before the first function.
pub(crate) struct Placed {
    pub(crate) base: Vec<u32>,
    pub(crate) func_off: Vec<u32>,
    /// Function offsets for `reloc::apply`: live functions at their packed offset, dead functions at the packed offset
    /// of the next live op (matching GPU `scan` / `cg_reloc` with zeroed dead sizes).
    pub(crate) reloc_func_off: Vec<u32>,
    pub(crate) pre: usize,
}

/// Measured & placed code layout produced by [`CpuBackend::plan_code`] and consumed by [`CpuBackend::emit_code_words`].
pub(crate) struct CodePlan {
    pub(crate) bh: Vec<u32>,
    pub(crate) sizes: Vec<u32>,
    pub(crate) op_off: Vec<u32>,
    pub(crate) total_words: u32,
    pub(crate) all_words: u32,
    pub(crate) far_calls: bool,
    /// Per-op selective far-call bitset (non-empty iff `total_words >= far_threshold` and `safe_far_reach > 0`).
    pub(crate) far_bits: Vec<u32>,
    pub(crate) placed: Option<Placed>,
    pub(crate) entry_off: u32,
}

impl CodePlan {
    #[inline]
    pub(crate) fn is_far_call(&self, op_idx: usize) -> bool {
        self.far_calls || (!self.far_bits.is_empty() && is_bit(&self.far_bits, op_idx))
    }

    #[inline]
    pub(crate) fn any_far_calls(&self) -> bool {
        self.far_calls || !self.far_bits.is_empty()
    }
}

#[inline]
pub(crate) fn is_bit(bits: &[u32], idx: usize) -> bool {
    (bits[idx >> 5] >> (idx & 31)) & 1 != 0
}

#[inline]
fn set_bit(bits: &mut [u32], idx: usize) {
    bits[idx >> 5] |= 1u32 << (idx & 31);
}

#[inline(always)]
fn mark_op_targets(ops: &[crate::ir::Op], bfo: &[u32], lo: usize, hi: usize, range: std::ops::Range<usize>, mut mark: impl FnMut(usize)) {
    for op in &ops[lo..hi] {
        if let Some(bid) = named_block(op)
            && let Some(&t) = bfo.get(bid as usize)
            && range.contains(&(t as usize))
        {
            mark(t as usize);
        }
    }
}

/// 1-bit-per-op bitset marking op 0, referenced branch/landing-pad targets, and live function starts (matching
/// `compile/mod.rs` bit-for-bit, ignoring dead/unsealed `block_first_op` entries).
pub(crate) fn block_heads(pool: &Pool, m: &ModuleBuf, funcs: Option<&Funcs>) -> Vec<u32> {
    let ops = m.ops();
    let n = ops.len();
    let nwords = n.div_ceil(32).max(1);
    let mut bits = vec![0u32; nwords];
    if n == 0 {
        return bits;
    }
    bits[0] |= 1;
    let bfo = &m.block_first_op.as_slice()[..m.n_blocks];
    let ffo = &m.func_first_op.as_slice()[..m.n_funcs];
    match funcs {
        Some(fs) => {
            if fs.of_id.len() == m.n_funcs {
                for (&o, &r) in ffo.iter().zip(&fs.of_id) {
                    if (o as usize) < n && (r == u32::MAX || fs.live[r as usize]) {
                        set_bit(&mut bits, o as usize);
                    }
                }
            } else {
                for &o in ffo {
                    if (o as usize) < n && fs.holder(o).is_none_or(|r| fs.live[r]) {
                        set_bit(&mut bits, o as usize);
                    }
                }
            }
            let pre = fs.starts.first().map_or(n, |&s| (s as usize).min(n));
            mark_op_targets(ops, bfo, 0, pre, 0..n, |t| set_bit(&mut bits, t));
            if n < 65536 {
                for (r, &live) in fs.live.iter().enumerate() {
                    let (s, e) = (fs.starts[r] as usize, fs.end(r, n) as usize);
                    let lim = if live { 0..n } else { s..e };
                    mark_op_targets(ops, bfo, s, e, lim, |t| set_bit(&mut bits, t));
                }
            } else {
                let bits_base = Shared(bits.as_mut_ptr());
                par_chunks(pool, fs.starts.len(), 256, &|lo, hi| {
                    for r in lo..hi {
                        let (s, e) = (fs.starts[r] as usize, fs.end(r, n) as usize);
                        let lim = if fs.live[r] { 0..n } else { s..e };
                        mark_op_targets(ops, bfo, s, e, lim, |t| unsafe {
                            AtomicU32::from_ptr(bits_base.p().add(t >> 5))
                                .fetch_or(1u32 << (t & 31), Ordering::Relaxed);
                        });
                    }
                });
            }
        }
        None => {
            for &o in ffo {
                if (o as usize) < n {
                    set_bit(&mut bits, o as usize);
                }
            }
            if n < 65536 {
                mark_op_targets(ops, bfo, 0, n, 0..n, |t| set_bit(&mut bits, t));
            } else {
                let bits_base = Shared(bits.as_mut_ptr());
                par_chunks(pool, n, 16384, &|lo, hi| {
                    mark_op_targets(ops, bfo, lo, hi, 0..n, |t| unsafe {
                        AtomicU32::from_ptr(bits_base.p().add(t >> 5)).fetch_or(1u32 << (t & 31), Ordering::Relaxed);
                    });
                });
            }
        }
    }
    bits
}

/// `(stencil_id, words, skip_first, skip_store, mov_d, fallthrough)` for `ops[idx]` inside `start..end` under
/// fallthrough `OP_BR` elision, short `K_B19` conditional branches, store-to-load forwarding, trailing dead-store
/// elision, `x12..x15` / `x19..x26` register-cache mirrors, and `far_calls`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn measure_op_at(
    ops: &[crate::ir::Op],
    tab: &Tables,
    bh: &[u32],
    block_first: &[u32],
    idx: usize,
    start: usize,
    end: usize,
    far_calls: bool,
) -> (u32, u32, u32, bool, u32, bool) {
    let raw = ops[idx];
    if is_fallthrough_br(ops, &raw, idx, end, block_first, |_| true) {
        return (tables::NO_STENCIL, 0, 0, false, 0, true);
    }
    let op_i = with_far_call(with_short_branch(raw, idx, start, end, block_first), far_calls);
    let (id, mut w) = tab.op_id_words(&op_i);
    let can_next = idx + 1 < end && !is_bit(bh, idx + 1);
    if op_i.code == OP_CONST {
        if tables::const_zero_store(&op_i) {
            return (id, 1, 0, false, 0, false);
        }
        if tables::const_direct_reg(&op_i) != 0 {
            let reg_only = (op_i.flags & FLAG_REG_ONLY_D) != 0;
            return (id, if reg_only { w - 1 } else { w }, 0, reg_only, 0, false);
        }
        let mov_d = tab.fill_d_mov(&op_i);
        let skip_st = (mov_d != 0 && (op_i.flags & FLAG_REG_ONLY_D) != 0)
            || (can_next && tab.can_skip_store(&op_i, &ops[idx + 1]));
        if mov_d != 0 {
            w += 1;
        }
        if skip_st {
            w -= 1;
        }
        return (id, w, 0, skip_st, mov_d, false);
    }
    if op_i.code == OP_MEMCPY {
        let can_prev = idx > start && !is_bit(bh, idx);
        let mc_mask = if can_prev {
            tables::can_forward_memcpy_mask(tab.op_prod_kind(&ops[idx - 1]), &ops[idx - 1], &op_i)
        } else {
            0
        };
        let out_w = if mc_mask == 1 || mc_mask == 2 { w - 1 } else { w };
        return (id, out_w, mc_mask, false, 0, false);
    }
    if op_i.code == OP_COPYN || op_i.code == OP_RAW_A64 || id == tables::NO_STENCIL {
        return (id, w, 0, false, 0, false);
    }
    let drw = tables::direct_reg_words(&op_i, id);
    if drw != tables::NO_DIRECT {
        return (id, drw, 0, false, 0, false);
    }
    let info1 = tab.info(id).1;
    let can_prev = idx > start && !is_bit(bh, idx);
    let is_mem_x9 = matches!(op_i.code, OP_LOAD | OP_LOAD_IDX | OP_STORE | OP_STORE_IDX);
    let x9_reg = tables::skip_x9_base_reg(&op_i);
    let skip_mask: u32 = if is_mem_x9 {
        let fwd_x9_d = x9_reg == 0
            && can_prev
            && tables::can_fwd_x9_direct(&op_i)
            && tab.can_forward_x9(&ops[idx - 1], &op_i, id);
        let skip_w0 = x9_reg != 0 || fwd_x9_d;
        let skip_w1 = tables::store_val_cache_reg(&op_i) != 0
            || tables::load_idx_cache_reg(&op_i) != 0
            || (x9_reg != 0 && can_prev && tab.can_forward_store_val(&ops[idx - 1], &op_i));
        let skip_w2 = tables::store_idx_cache_reg(&op_i) != 0;
        u32::from(skip_w0)
            | (u32::from(skip_w1) << 1)
            | (u32::from(skip_w2) << 2)
            | (u32::from(fwd_x9_d) << 4)
    } else {
        let ra_p = tables::patch_ra_reg(&op_i, info1);
        let rb_p = tables::patch_rb_reg(&op_i, info1);
        let fwd_w3 = ra_p == 0 && can_prev && tables::can_forward_ovf_w3(&ops[idx - 1], &op_i);
        let skip_w0 = ra_p != 0 || fwd_w3 || (can_prev && tab.can_forward(&ops[idx - 1], &op_i, id));
        let skip_w1 = rb_p != 0;
        u32::from(skip_w0) | (u32::from(skip_w1) << 1) | (u32::from(fwd_w3) << 3)
    };
    let n_skip = (skip_mask & 1) + ((skip_mask >> 1) & 1) + ((skip_mask >> 2) & 1);
    let mov_d = tab.fill_d_mov(&op_i);
    let skip_st = (mov_d != 0 && (op_i.flags & FLAG_REG_ONLY_D) != 0)
        || (can_next && tab.can_skip_store(&op_i, &ops[idx + 1]));
    let body_len = w - u32::from(skip_st) - n_skip;
    let patch_rd = mov_d != 0 && ((info1 >> 29) & 1) != 0 && (if skip_st { body_len >= 1 } else { body_len >= 2 });
    let out_w = body_len + u32::from(mov_d != 0 && !patch_rd);
    (id, out_w, skip_mask, skip_st, mov_d, false)
}

impl CpuBackend {
    /// Words and offset of every op, and the image's code words (every function kept).
    fn place(&self, m: &ModuleBuf, bh: &[u32], far_calls: bool, far_bits: &[u32]) -> (Vec<u32>, Vec<u32>, u32) {
        let (ops, tab, pool) = (m.ops(), &self.tables, self.pool);
        let block_first = &m.block_first_op.as_slice()[..m.n_blocks];
        let n = ops.len();
        let mut sizes = vec![0u32; n];
        const CH: usize = 8192;
        let nch = n.div_ceil(CH).max(1);
        let sums: Vec<AtomicU32> = (0..nch).map(|_| AtomicU32::new(0)).collect();
        {
            let sp = Shared(sizes.as_mut_ptr());
            par_chunks(pool, n, CH, &|lo, hi| {
                let mut sum = 0u32;
                for idx in lo..hi {
                    let far = far_calls || (!far_bits.is_empty() && is_bit(far_bits, idx));
                    let (_, w, _, _, _, _) = measure_op_at(ops, tab, bh, block_first, idx, 0, n, far);
                    unsafe { *sp.p().add(idx) = w };
                    sum += w;
                }
                sums[lo / CH].store(sum, Ordering::Relaxed);
            });
        }
        let mut base = Vec::with_capacity(nch);
        let mut acc = 0u32;
        for s in &sums {
            base.push(acc);
            acc = acc.wrapping_add(s.load(Ordering::Relaxed));
        }
        let mut op_off = vec![0u32; n];
        {
            let sp = Shared(op_off.as_mut_ptr());
            let sizes = &sizes;
            par_chunks(pool, n, CH, &|lo, hi| {
                let mut a = base[lo / CH];
                #[allow(clippy::needless_range_loop)]
                for i in lo..hi {
                    unsafe { *sp.p().add(i) = a };
                    a = a.wrapping_add(sizes[i]);
                }
            });
        }
        (sizes, op_off, acc)
    }

    /// `place` for a stripped image, by function: measures each function in parallel with store-to-load register
    /// forwarding; its ops' places are worked out where they are emitted. Returns `(kept_words, all_words, placed)`.
    fn place_by_function(
        &self,
        m: &ModuleBuf,
        fs: &Funcs,
        bh: &[u32],
        far_calls: bool,
        far_bits: &[u32],
    ) -> (u32, u32, Placed) {
        let (ops, tab, pool) = (m.ops(), &self.tables, self.pool);
        let block_first = &m.block_first_op.as_slice()[..m.n_blocks];
        let n = ops.len();
        let nf = fs.starts.len();
        let pre = fs.starts.first().map_or(n, |&s| s as usize);
        let range = |r: usize| (fs.starts[r] as usize, fs.end(r, n) as usize);
        let may_be_far = m.bound_words >= self.far_threshold as u64 || (n > 0 && m.bound_words == 0);
        let far_at = |idx: usize| far_calls || (!far_bits.is_empty() && is_bit(far_bits, idx));
        let mut words = vec![0u32; nf];
        {
            let wp = Shared(words.as_mut_ptr());
            par_chunks(pool, nf, 64, &|lo, hi| {
                for r in lo..hi {
                    if !may_be_far && !fs.live[r] {
                        continue;
                    }
                    let (s, e) = range(r);
                    let w: u32 = (s..e)
                        .map(|idx| measure_op_at(ops, tab, bh, block_first, idx, s, e, far_at(idx)).1)
                        .sum();
                    unsafe { *wp.p().add(r) = w };
                }
            });
        }
        let pre_words: u32 = (0..pre)
            .map(|idx| measure_op_at(ops, tab, bh, block_first, idx, 0, pre, far_at(idx)).1)
            .sum();
        let mut base = Vec::with_capacity(nf);
        let mut reloc_base = Vec::with_capacity(nf);
        let (mut all, mut acc) = (pre_words, pre_words);
        for (&w, &live) in words.iter().zip(&fs.live) {
            base.push(if live { acc } else { all });
            reloc_base.push(acc);
            all = all.wrapping_add(w);
            acc = acc.wrapping_add(if live { w } else { 0 });
        }
        // Each function id's first word: its function's (or, for an id that starts inside one, that op's).
        let ffo = &m.func_first_op.as_slice()[..m.n_funcs];
        let func_off: Vec<u32> = ffo
            .iter()
            .zip(&fs.of_id)
            .map(|(&o, &r)| match r as usize {
                r if r == u32::MAX as usize => (0..(o as usize).min(pre))
                    .map(|i| measure_op_at(ops, tab, bh, block_first, i, 0, pre, far_at(i)).1)
                    .sum(),
                r => {
                    let s = fs.starts[r] as usize;
                    if o as usize == s || (!may_be_far && !fs.live[r]) {
                        base[r]
                    } else {
                        let e = fs.end(r, n) as usize;
                        (s..o as usize).fold(base[r], |b, i| {
                            b.wrapping_add(measure_op_at(ops, tab, bh, block_first, i, s, e, far_at(i)).1)
                        })
                    }
                }
            })
            .collect();
        let reloc_func_off: Vec<u32> = ffo
            .iter()
            .zip(&fs.of_id)
            .enumerate()
            .map(|(id, (_, &r))| match r as usize {
                r if r != u32::MAX as usize && !fs.live[r] => reloc_base[r],
                _ => func_off[id],
            })
            .collect();
        (acc, all, Placed { base, func_off, reloc_func_off, pre })
    }

    pub fn new() -> Self {
        Self::with_pool(shared_pool())
    }

    pub fn with_pool(pool: &'static Pool) -> Self {
        CpuBackend { tables: Tables::new(), pool, strip: false, far_threshold: FAR_CALL_WORDS }
    }

    /// Leave out of the written image every function nothing in it refers to (`strip.rs`, as `ld -dead_strip`). Every
    /// function is still emitted and checked. Off by default: the GPU path writes every function, and the twin's
    /// output is compared with it byte for byte.
    pub fn dead_strip(mut self, on: bool) -> Self {
        self.strip = on;
        self
    }

    /// Code-size threshold (in 32-bit instruction words) at or above which near direct calls (`OP_CALL`/`OP_TAILCALL`
    /// with `flags & 7 == 0`) are promoted to far `adrp`/`add`/`blr` (`sub = 1`). Defaults to `FAR_CALL_WORDS` (128 MiB).
    pub fn far_call_threshold(mut self, words: u32) -> Self {
        self.far_threshold = words.max(1);
        self
    }

    /// Compile `m` into an executable at `path` (identifier in the signature: the file name, as on the GPU path).
    /// An op the back end cannot emit fails it, also in a function the image leaves out.
    pub fn compile(&self, m: &ModuleBuf, path: &str) -> Result<CpuTimes, String> {
        match self.compile_collect(m, path) {
            Ok(tm) if !tm.dead_rejects.is_empty() => {
                let _ = std::fs::remove_file(path);
                Err(CompileError::Ops(tm.dead_rejects).message(m))
            }
            r => r.map_err(|e| e.message(m)),
        }
    }

    /// `compile`, but a module with ops the back end cannot emit fails with every one of them (`CompileError::Ops`),
    /// so a caller can deal with all of them before the next run.
    /// The stages write straight into the output file, mapped; it is removed if they fail.
    pub fn compile_collect(&self, m: &ModuleBuf, path: &str) -> Result<CpuTimes, CompileError> {
        let ident = Path::new(path).file_name().and_then(|s| s.to_str()).unwrap_or("concorde_out");
        let ident: String = ident.chars().take(40).collect();
        let r = self.compile_to(m, &ident, Sink::File(Path::new(path)));
        if r.is_err() {
            let _ = std::fs::remove_file(path);
        }
        r.map(|x| x.1)
    }

    /// The executable's bytes for signature identifier `ident` (an op the back end cannot emit fails it, as `compile`).
    pub fn compile_bytes(&self, m: &ModuleBuf, ident: &str) -> Result<(CpuImage, CpuTimes), String> {
        match self.compile_to(m, ident, Sink::Memory) {
            Ok((_, tm)) if !tm.dead_rejects.is_empty() => Err(CompileError::Ops(tm.dead_rejects).message(m)),
            Ok((img, tm)) => Ok((img.ok_or("no image")?, tm)),
            Err(e) => Err(e.message(m)),
        }
    }

    /// The stages, writing the executable to `sink` (the image comes back for `Sink::Memory`).
    fn compile_to(
        &self,
        m: &ModuleBuf,
        ident: &str,
        sink: Sink<'_>,
    ) -> Result<(Option<CpuImage>, CpuTimes), CompileError> {
        if m.has_native_fns() || !m.func_order.is_empty() {
            return crate::native::compile_native_macho(self, m, ident, sink);
        }
        crate::macho::check_ids(m).map_err(CompileError::Other)?;
        let mr = ModRef(m);
        let t = Instant::now();
        // What the frontend worked out ahead (`ModuleBuf::strip_plan`), else worked out here.
        let funcs = (self.strip && m.strip_plan.is_none()).then(|| {
            let _span = concorde_cpu::trace::span("codegen: what the image keeps");
            Funcs::reachable(m)
        });
        let strip_ms = t.elapsed().as_secs_f64() * 1e3;
        let fr = if self.strip { funcs.as_ref().or(m.strip_plan.as_deref()) } else { None };
        let may_be_far = m.bound_words >= self.far_threshold as u64;
        std::thread::scope(|s| {
            // The image template (host work, no pool) is built beside the measure pass and the emit, which needs only
            // its shape (`build_image_with`).
            let (tx, rx) = std::sync::mpsc::sync_channel(1);
            let h = s.spawn(move || {
                let mr = mr;
                let t = Instant::now();
                let _span = concorde_cpu::trace::span("codegen: image template");
                let img = build_image_with_far(mr.0, ident, fr, may_be_far, &mut |shape, le| {
                    let _ = tx.send((shape, le));
                });
                (img, t.elapsed().as_secs_f64() * 1e3)
            });
            let mut r = self.compile_rest(m, sink, h, rx, fr);
            if let Ok((_, tm)) = &mut r {
                tm.strip_ms = strip_ms;
                if let Some(f) = fr {
                    tm.funcs = f.starts.len();
                    tm.kept_funcs = f.live.iter().filter(|&&l| l).count();
                }
            }
            r
        })
    }

    fn compile_rest(
        &self,
        m: &ModuleBuf,
        sink: Sink<'_>,
        image: std::thread::ScopedJoinHandle<'_, (crate::macho::Image, f64)>,
        shape: std::sync::mpsc::Receiver<(Shape, u64)>,
        funcs: Option<&Funcs>,
    ) -> Result<(Option<CpuImage>, CpuTimes), CompileError> {
        let t_all = Instant::now();
        let mut tm = CpuTimes::default();
        let pool = self.pool;

        // measure + exclusive scan. Every op is measured. Stripping (`funcs`), only the kept functions' ops get places
        // here: one after the other in the image.
        let t = Instant::now();
        let n = m.n_ops;
        let plan = self.plan_code(m, funcs);
        let (total, entry_off) = (plan.total_words, plan.entry_off);
        tm.measure_scan_ms = t.elapsed().as_secs_f64() * 1e3;
        let join = |h: std::thread::ScopedJoinHandle<'_, (crate::macho::Image, f64)>| {
            h.join().map_err(|_| CompileError::Other("image template panicked".into()))
        };

        // The code's layout, from the image's shape: the emit does not wait for the image's symbols (without a shape,
        // the template's thread failed: from the whole image).
        let t = Instant::now();
        let func_first = &m.func_first_op.as_slice()[..m.n_funcs];
        // Stripping: the kept ops' places, written where they are emitted, for the unwind tables.
        let mut kept_off: Vec<std::mem::MaybeUninit<u32>> = Vec::new();
        if funcs.is_some() {
            kept_off.reserve_exact(n);
            // SAFETY: `MaybeUninit` needs no initialization.
            unsafe { kept_off.set_len(n) };
        }
        let mut image = Some(image);
        let (early, l0) = match shape.recv() {
            Ok((sh, le_bound)) => {
                let l0 = link::early_layout(total as u64, entry_off, &sh);
                (None, (l0, link::file_bound(&l0, le_bound)))
            }
            Err(_) => {
                let (img, ms) = join(image.take().unwrap_or_else(|| unreachable!()))?;
                let l = link::layout(total as u64, entry_off, &img);
                (Some((img, ms)), (l, l[LF_FILE_SIZE as usize] as usize))
            }
        };
        let (l0, bound) = l0;
        // (Sized for the file at most; pages past its end are never touched.)
        let mut out = vec![0u32; bound.div_ceil(4)];
        let text_words = l0[LF_TEXT_WORDS as usize] as usize;
        tm.layout_image_ms = t.elapsed().as_secs_f64() * 1e3;

        // emit
        let t = Instant::now();
        let emit_res = self.emit_code_words(m, funcs, &plan, &l0, &mut out, &mut kept_off);
        tm.emit_ms = t.elapsed().as_secs_f64() * 1e3;

        // The whole image, whose layout must be the code's (its error first, as on the GPU path).
        let t = Instant::now();
        let (mut img, image_ms) = match early {
            Some(x) => x,
            None => join(image.take().unwrap_or_else(|| unreachable!()))?,
        };
        if let Some(e) = img.error.take() {
            return Err(CompileError::Other(e));
        }
        tm.image_ms = image_ms;
        let l = link::layout(total as u64, entry_off, &img);
        if link::EMIT_FIELDS.iter().any(|&f| l[f as usize] != l0[f as usize]) {
            return Err(CompileError::Other("code generation: the image's layout is not its code's".into()));
        }
        let file_size = l[LF_FILE_SIZE as usize] as usize;
        if out.len() * 4 < file_size {
            out.resize(file_size.div_ceil(4), 0);
        }
        let op = Shared(out.as_mut_ptr());
        link::image_patch(&mut img.blob, &img.patches, &l);
        {
            let blob = &img.blob;
            // Every region is copied in 64 KiB pieces.
            let mut pieces = Vec::new();
            for r in &img.regions {
                let dest = link::region_dest(r, &l);
                for off in (0..r[1] as usize).step_by(1 << 16) {
                    pieces.push((r[0] as usize + off, dest + off, (r[1] as usize - off).min(1 << 16)));
                }
            }
            par_chunks(pool, pieces.len(), 8, &|lo, hi| {
                for &(src, dst, len) in &pieces[lo..hi] {
                    unsafe {
                        std::ptr::copy_nonoverlapping(blob.as_ptr().add(src), (op.p() as *mut u8).add(dst), len & !3)
                    };
                }
            });
        }
        tm.layout_image_ms += t.elapsed().as_secs_f64() * 1e3;

        let t = Instant::now();
        tm.dead_rejects = emit_res?;

        let bytes_ptr = Shared(op.p());
        let reloc_fo = plan.placed.as_ref().map(|p| &p.reloc_func_off[..]);
        reloc::apply(&img.relocs, &plan.op_off, func_first, reloc_fo, &l, bytes_ptr.p() as *mut u8);
        // The unwind tables name kept ops only (and `n`, the end of the code).
        let off = |i: u32| match (funcs, i as usize) {
            (_, i) if i >= n => total,
            // SAFETY: a kept op's place, written by its emit (every kept op was emitted: none failed).
            (Some(_), i) => unsafe { kept_off[i].assume_init() },
            (None, i) => plan.op_off[i],
        };
        crate::unwind::apply(&img.unwind_recs, off, &l, bytes_ptr.p() as *mut u8);
        tm.emit_ms += t.elapsed().as_secs_f64() * 1e3;

        // code signature: one SHA-256 per 4 KiB page of [0, signature offset)
        let t = Instant::now();
        let nslots = l[LF_NSLOTS as usize] as usize;
        let sig_off = l[LF_SIG_OFF as usize] as usize;
        let hash_base = sig_off + 20 + l[LF_HASH_OFF as usize] as usize;
        let sha_chunk = nslots.div_ceil(pool.threads() * 8).clamp(16, 128);
        par_chunks(pool, nslots, sha_chunk, &|lo, hi| {
            for g in lo..hi {
                let start = g * 4096;
                let end = (start + 4096).min(sig_off);
                let bytes = unsafe { std::slice::from_raw_parts((bytes_ptr.p() as *mut u8).add(start), end - start) };
                let h = sha256(bytes);
                unsafe {
                    std::ptr::copy_nonoverlapping(h.as_ptr(), (bytes_ptr.p() as *mut u8).add(hash_base + 32 * g), 32)
                };
            }
        });
        tm.sha_ms = t.elapsed().as_secs_f64() * 1e3;

        tm.file_bytes = file_size;
        tm.text_bytes = text_words * 4;
        let img = CpuImage { words: out, len: file_size };
        let t = Instant::now();
        let img = match sink {
            Sink::Memory => Some(img),
            Sink::File(path) => {
                write_file(pool, path, img.bytes()).map_err(CompileError::Other)?;
                None
            }
        };
        tm.write_ms = t.elapsed().as_secs_f64() * 1e3;
        tm.total_ms = t_all.elapsed().as_secs_f64() * 1e3;
        Ok((img, tm))
    }

    /// Measure & place all ops of `m` (with optional dead-stripping `funcs`) for container-independent code emission
    /// (used by `elf.rs`).
    pub(crate) fn plan_code(&self, m: &ModuleBuf, funcs: Option<&Funcs>) -> CodePlan {
        let pool = self.pool;
        let bh = block_heads(pool, m, funcs);
        let (mut sizes, mut op_off, mut total_words, mut placed, mut all_words) = match funcs {
            Some(fs) => {
                let (total, all, p) = self.place_by_function(m, fs, &bh, false, &[]);
                (vec![], vec![], total, Some(p), all)
            }
            None => {
                let (sizes, op_off, total) = self.place(m, &bh, false, &[]);
                (sizes, op_off, total, None, total)
            }
        };
        let mut far_calls = false;
        let mut far_bits = Vec::new();
        let func_first = &m.func_first_op.as_slice()[..m.n_funcs];
        let n_funcs = m.n_funcs;
        if total_words >= self.far_threshold {
            let ops = m.ops();
            let n = ops.len();
            let near_calls: u64 = match funcs {
                Some(fs) => {
                    let pre = fs.starts.first().map_or(n, |&s| (s as usize).min(n));
                    let mut c = ops[..pre].iter().filter(|op| is_near_call(op)).count() as u64;
                    for (r, &live) in fs.live.iter().enumerate() {
                        if live {
                            let s = fs.starts[r] as usize;
                            let e = fs.end(r, n) as usize;
                            c += ops[s..e].iter().filter(|op| is_near_call(op)).count() as u64;
                        }
                    }
                    c
                }
                None => ops.iter().filter(|op| is_near_call(op)).count() as u64,
            };
            let safe_reach = safe_far_reach(self.far_threshold, near_calls);
            if safe_reach == 0 {
                far_calls = true;
            } else {
                far_bits = vec![0u32; n.div_ceil(32)];
                match (funcs, placed.as_ref()) {
                    (Some(fs), Some(p)) => {
                        let tab = &self.tables;
                        let block_first = &m.block_first_op.as_slice()[..m.n_blocks];
                        let fb = Shared(far_bits.as_mut_ptr());
                        par_chunks(pool, fs.starts.len() + 1, 32, &|lo, hi| {
                            for u in lo..hi {
                                let (s, e, live, mut b) = match u.checked_sub(1) {
                                    None => (0, p.pre, true, 0u32),
                                    Some(r) => (fs.starts[r] as usize, fs.end(r, n) as usize, fs.live[r], p.base[r]),
                                };
                                if !live {
                                    continue;
                                }
                                for idx in s..e {
                                    let op = &ops[idx];
                                    if is_near_call(op)
                                        && (op.a as usize) < n_funcs
                                        && (func_first[op.a as usize] as usize) < n
                                        && p.func_off[op.a as usize].abs_diff(b) >= safe_reach
                                    {
                                        unsafe {
                                            AtomicU32::from_ptr(fb.p().add(idx >> 5))
                                                .fetch_or(1u32 << (idx & 31), Ordering::Relaxed);
                                        }
                                    }
                                    let (_, w, _, _, _, _) =
                                        measure_op_at(ops, tab, &bh, block_first, idx, s, e, false);
                                    b = b.wrapping_add(w);
                                }
                            }
                        });
                    }
                    _ => {
                        let n_words = far_bits.len();
                        let fb = Shared(far_bits.as_mut_ptr());
                        par_chunks(pool, n_words, 1024, &|lo_w, hi_w| {
                            for wid in lo_w..hi_w {
                                let base = wid << 5;
                                let end = (base + 32).min(n);
                                let mut mask = 0u32;
                                for gid in base..end {
                                    let op = &ops[gid];
                                    if is_near_call(op) && (op.a as usize) < n_funcs {
                                        let callee_op = func_first[op.a as usize] as usize;
                                        if callee_op < n && op_off[callee_op].abs_diff(op_off[gid]) >= safe_reach {
                                            mask |= 1u32 << (gid & 31);
                                        }
                                    }
                                }
                                unsafe { *fb.p().add(wid) = mask };
                            }
                        });
                    }
                }
            }
            (sizes, op_off, total_words, placed, all_words) = match funcs {
                Some(fs) => {
                    let (total, all, p) = self.place_by_function(m, fs, &bh, far_calls, &far_bits);
                    (vec![], vec![], total, Some(p), all)
                }
                None => {
                    let (sizes, op_off, total) = self.place(m, &bh, far_calls, &far_bits);
                    (sizes, op_off, total, None, total)
                }
            };
        }
        let entry_off = match placed.as_ref().map(|p| &p.func_off[..]) {
            Some(fo) => fo.get(m.entry_func as usize).copied().unwrap_or(0),
            None => op_off.get(*func_first.get(m.entry_func as usize).unwrap_or(&0) as usize).copied().unwrap_or(0),
        };
        CodePlan { bh, sizes, op_off, total_words, all_words, far_calls, far_bits, placed, entry_off }
    }

    /// Emit all planned ops into `out` starting at `l[LF_TEXT_OFF] >> 2`, populating `kept_off` (when `funcs.is_some()`).
    /// Returns `Ok(dead_rejects)` when every live op succeeded, or `Err(CompileError::Ops(rejects))` if any live op failed.
    pub(crate) fn emit_code_words(
        &self,
        m: &ModuleBuf,
        funcs: Option<&Funcs>,
        plan: &CodePlan,
        l: &[u64; N_LAYOUT],
        out: &mut [u32],
        kept_off: &mut [std::mem::MaybeUninit<u32>],
    ) -> Result<Vec<(u32, &'static str)>, CompileError> {
        let pool = self.pool;
        let ops = m.ops();
        let n = ops.len();
        let tab = &self.tables;
        let func_first = &m.func_first_op.as_slice()[..m.n_funcs];
        let block_first = &m.block_first_op.as_slice()[..m.n_blocks];
        let func_off = plan.placed.as_ref().map(|p| &p.func_off[..]);
        let op = Shared(out.as_mut_ptr());
        let bad_ops: std::sync::Mutex<Vec<(u32, &'static str, bool)>> = Default::default();
        let text_words = l[LF_TEXT_WORDS as usize] as usize;
        let text_w0 = (l[LF_TEXT_OFF as usize] >> 2) as usize;
        let text_vm = l[LF_TEXT_VM as usize];
        let ctx = emit::EmitCtx {
            t: tab,
            op_off: &plan.op_off,
            block_first,
            func_first,
            layout: l,
            func_off,
            local: None,
            raw_a64: &m.raw_a64,
            extra_rodata: None,
        };
        let bh = &plan.bh;
        let far_calls = plan.far_calls;
        let emit_one = |ectx: &emit::EmitCtx<'_>,
                        i: usize,
                        s_lo: usize,
                        s_hi: usize,
                        w0: usize,
                        live: bool,
                        far: bool,
                        (id, skip, skip_st, mov_d, fallthrough): (u32, u32, bool, u32, bool),
                        words: &mut [u32],
                        bad: &mut Vec<(u32, &'static str, bool)>| {
            if fallthrough {
                return;
            }
            let op_i = with_far_call(with_short_branch(ops[i], i, s_lo, s_hi, block_first), far);
            let can_prev = skip == 0 && i > s_lo && !is_bit(bh, i);
            let mov_b = if can_prev { tab.forward_b_mov(&ops[i - 1], &op_i, id) } else { 0 };
            let fwd_x9 = can_prev && mov_b == 0 && tab.can_forward_x9(&ops[i - 1], &op_i, id);
            let st = emit::emit_op_id(ectx, &op_i, id, skip, skip_st, mov_b, fwd_x9, mov_d, words, text_vm + 4 * w0 as u64);
            if st.bad_id {
                bad.push((i as u32, BAD_ID_MSG, live));
            }
            if st.no_stencil || st.bad {
                bad.push((i as u32, if st.no_stencil { NO_STENCIL_MSG } else { NO_FIT_MSG }, live));
            }
        };
        match (funcs, &plan.placed) {
            (Some(fs), Some(p)) => {
                let ko = KeptOff(kept_off.as_mut_ptr());
                par_chunks(pool, fs.starts.len() + 1, 32, &|lo, hi| {
                    let (mut bad, mut scratch) = (vec![], Vec::<u32>::new());
                    let (mut ids, mut offs) = (Vec::<(u32, u32, bool, u32, bool)>::new(), Vec::<u32>::new());
                    for u in lo..hi {
                        let (s, e, live, b0) = match u.checked_sub(1) {
                            None => (0, p.pre, true, 0),
                            Some(r) => (fs.starts[r] as usize, fs.end(r, n) as usize, fs.live[r], p.base[r]),
                        };
                        let dead_far = !live && (far_calls || !plan.far_bits.is_empty() || plan.all_words >= self.far_threshold);
                        ids.clear();
                        offs.clear();
                        let mut b = b0;
                        for idx in s..e {
                            let op_far = if live { plan.is_far_call(idx) } else { dead_far };
                            let (id, w, skip, skip_st, mov_d, ft) =
                                measure_op_at(ops, tab, bh, block_first, idx, s, e, op_far);
                            ids.push((id, skip, skip_st, mov_d, ft));
                            offs.push(b);
                            b = b.wrapping_add(w);
                        }
                        offs.push(b);
                        let lctx = emit::EmitCtx { local: Some((s, &offs[..e - s])), ..ctx };
                        for i in s..e {
                            let (w0, nw) = (offs[i - s], (offs[i - s + 1] - offs[i - s]) as usize);
                            if let Some(&o) = named_block(&ops[i]).and_then(|b| block_first.get(b as usize))
                                && !(s..e).contains(&(o as usize))
                            {
                                bad.push((i as u32, OUT_MSG, live));
                                continue;
                            }
                            let words = if live {
                                debug_assert!(w0 as usize + nw <= text_words);
                                unsafe {
                                    (*ko.p().add(i)).write(w0);
                                    std::slice::from_raw_parts_mut(op.p().add(text_w0 + w0 as usize), nw)
                                }
                            } else {
                                scratch.resize(nw.max(scratch.len()), 0);
                                &mut scratch[..nw]
                            };
                            let op_far = if live { plan.is_far_call(i) } else { dead_far };
                            emit_one(&lctx, i, s, e, w0 as usize, live, op_far, ids[i - s], words, &mut bad);
                        }
                    }
                    if !bad.is_empty() {
                        bad_ops.lock().unwrap().extend(bad);
                    }
                });
            }
            _ => par_chunks(pool, n, 4096, &|lo, hi| {
                let mut bad = vec![];
                for i in lo..hi {
                    let (w0, nw) = (plan.op_off[i] as usize, plan.sizes[i] as usize);
                    debug_assert!(w0 + nw <= text_words);
                    let words = unsafe { std::slice::from_raw_parts_mut(op.p().add(text_w0 + w0), nw) };
                    let op_far = plan.is_far_call(i);
                    let (id, _, skip, skip_st, mov_d, ft) =
                        measure_op_at(ops, tab, bh, block_first, i, 0, n, op_far);
                    emit_one(&ctx, i, 0, n, w0, true, op_far, (id, skip, skip_st, mov_d, ft), words, &mut bad);
                }
                if !bad.is_empty() {
                    bad_ops.lock().unwrap().extend(bad);
                }
            }),
        }
        let mut bad = bad_ops.into_inner().unwrap();
        bad.sort_unstable();
        let rejects: Vec<(u32, &'static str)> = bad.iter().map(|&(i, why, _)| (i, why)).collect();
        if bad.iter().any(|x| x.2) {
            return Err(CompileError::Ops(rejects));
        }
        Ok(rejects)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::Op;

    /// An addition inside of an object has no stencil of its own: it must not count as missing, or lowering replaces the
    /// whole function by a stub.
    #[test]
    fn a_step_inside_an_object_has_the_stencil_of_a_plain_addition() {
        for x86 in [false, true] {
            let sc = StencilCheck::for_arch(x86);
            let op = |code, ty, b| Op { code, ty, flags: 0, d: 32, a: 16, b };
            assert_eq!(sc.first_missing(&[op(OP_ADD, TY_PTR, 24), op(OP_ADDI, TY_PTR, 8)]), None);
            assert_eq!(sc.first_missing(&[op(OP_ADDI, TY_PTR, 8), op(OP_MUL, TY_PTR, 24)]), Some(1));
        }
        assert_eq!(Op { code: OP_SUB, ty: TY_PTR, ..Op::default() }.step_as_plain(), None);
        assert_eq!(Op { code: OP_ADDI, ty: TY_I64, ..Op::default() }.step_as_plain(), None);
    }
}
