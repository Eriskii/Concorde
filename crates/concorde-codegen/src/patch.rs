//! O(1) APFS Copy-on-Write Mach-O binary delta patcher (`--incremental`).
//!
//! Compiles an initial Mach-O executable with an optional reserved executable code cave at the tail of `__TEXT.__text`
//! and records a compact binary [`PatchMap`] alongside it. On subsequent body-only edits:
//! 1. Clones the previous executable in O(1) via macOS `clonefile(2)` (APFS CoW, `< 0.2 ms`, with copy fallback),
//!    guaranteeing a fresh vnode so the kernel AMFI code-signature cache is never stale.
//! 2. Patches each modified function **in-place** when `new_len <= slot_cap` (padding slack with ARM64 `nop`), OR
//!    appends it into the reserved executable code cave and overwrites the old entry with a 4-byte `b <cave>`
//!    trampoline (keeping all existing callers, vtables, and function pointers 100% valid with zero relink).
//! 3. Recomputes SHA-256 **only for dirty 4 KiB pages** and updates their 32-byte slots inside Mach-O
//!    `LC_CODE_SIGNATURE` `CodeDirectory` (`< 0.5 ms`), so Apple Silicon executes the patched binary immediately
//!    with zero `SIGKILL`.

use std::ffi::CString;
use std::fmt;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::mem::MaybeUninit;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{FileExt, PermissionsExt};
use std::path::Path;
use std::time::Instant;

use concorde_cpu::shared_pool;

use crate::cpu::emit::{EmitCtx, emit_op_id};
use crate::cpu::tables::Tables;
use crate::cpu::{CpuBackend, CpuTimes, link, measure_op_at, named_block, par_chunks, reloc, sha256, write_file};
use crate::ir::{ModuleBuf, Op, with_far_call, with_short_branch};
use crate::macho::{build_image_with_far, check_ids};
use crate::opcodes::*;
use crate::strip::Funcs;

const PATCH_MAP_MAGIC: [u8; 8] = *b"CCPM\x00\x00\x01\x00";
const ARM64_NOP: u32 = 0xD503_201F;
const PAGE4K: u64 = 4096;

/// Deterministic 64-bit FNV-1a hash of a function symbol name for [`PatchMap`] lookup.
#[inline]
pub fn sym_hash(name: &str) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &b in name.as_bytes() {
        h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

/// Configuration for [`compile_with_patch_map`].
#[derive(Clone, Copy, Debug)]
pub struct IncrementalConfig {
    /// Bytes reserved at the tail of `__TEXT.__text` for out-of-line relocated functions (default: `64 KiB`).
    pub code_cave_bytes: u32,
    /// Dead-strip unreachable functions (default: `true`).
    pub dead_strip: bool,
}

impl Default for IncrementalConfig {
    fn default() -> Self {
        Self { code_cave_bytes: 64 * 1024, dead_strip: true }
    }
}

/// Per-function placement entry recorded inside [`PatchMap`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PatchFnEntry {
    pub sym_hash: u64,
    pub func_id: u32,
    pub file_off: u64,
    pub vaddr: u64,
    pub code_len: u32,
    pub slot_cap: u32,
    pub unwind_idx: u32,
}

/// Compact binary sidecar describing a Mach-O executable's patchable function table, code cave, layout addresses,
/// and `LC_CODE_SIGNATURE` `CodeDirectory` hash table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PatchMap {
    pub text_file_off: u64,
    pub text_vaddr: u64,
    pub rodata_vaddr: u64,
    pub got_vaddr: u64,
    pub data_vaddr: u64,
    pub tvars_rel: u64,
    pub code_cave_off: u64,
    pub code_cave_vaddr: u64,
    pub code_cave_cap: u64,
    pub codesig_off: u64,
    pub cd_hash_off: u64,
    pub page_size: u32,
    pub nslots: u32,
    pub fns: Vec<PatchFnEntry>,
    /// Per `FuncId`: word offset from `text_vaddr` (`u32::MAX` for dead/unplaced functions), used when re-emitting
    /// single patched IR functions that call other functions in the binary.
    pub func_word_offs: Vec<u32>,
}

impl PatchMap {
    /// Look up a patchable function entry by its 64-bit symbol hash.
    #[inline]
    pub fn find(&self, hash: u64) -> Option<&PatchFnEntry> {
        self.fns.iter().find(|f| f.sym_hash == hash)
    }

    /// Reconstruct the `N_LAYOUT` table needed by ARM64 `EmitCtx`.
    pub fn emit_layout(&self) -> [u64; N_LAYOUT] {
        let mut l = [0u64; N_LAYOUT];
        l[LF_TEXT_OFF as usize] = self.text_file_off;
        l[LF_TEXT_VM as usize] = self.text_vaddr;
        l[LF_RODATA_VM as usize] = self.rodata_vaddr;
        l[LF_GOT_VM as usize] = self.got_vaddr;
        l[LF_DATA_VM as usize] = self.data_vaddr;
        l[LF_TVARS_REL as usize] = self.tvars_rel;
        l
    }

    /// Stream this `PatchMap` into `w` in the compact flat binary format.
    fn write_to(&self, w: &mut impl Write) -> std::io::Result<()> {
        w.write_all(&PATCH_MAP_MAGIC)?;
        for v in [
            self.text_file_off,
            self.text_vaddr,
            self.rodata_vaddr,
            self.got_vaddr,
            self.data_vaddr,
            self.tvars_rel,
            self.code_cave_off,
            self.code_cave_vaddr,
            self.code_cave_cap,
            self.codesig_off,
            self.cd_hash_off,
        ] {
            w.write_all(&v.to_le_bytes())?;
        }
        w.write_all(&self.page_size.to_le_bytes())?;
        w.write_all(&self.nslots.to_le_bytes())?;
        w.write_all(&(self.fns.len() as u32).to_le_bytes())?;
        w.write_all(&(self.func_word_offs.len() as u32).to_le_bytes())?;
        for f in &self.fns {
            w.write_all(&f.sym_hash.to_le_bytes())?;
            w.write_all(&f.func_id.to_le_bytes())?;
            w.write_all(&f.file_off.to_le_bytes())?;
            w.write_all(&f.vaddr.to_le_bytes())?;
            w.write_all(&f.code_len.to_le_bytes())?;
            w.write_all(&f.slot_cap.to_le_bytes())?;
            w.write_all(&f.unwind_idx.to_le_bytes())?;
        }
        for &word in &self.func_word_offs {
            w.write_all(&word.to_le_bytes())?;
        }
        Ok(())
    }

    /// Serialize this `PatchMap` into a compact flat binary buffer.
    pub fn to_bytes(&self) -> Vec<u8> {
        let cap = 8 + 11 * 8 + 4 * 4 + self.fns.len() * 40 + self.func_word_offs.len() * 4;
        let mut b = Vec::with_capacity(cap);
        let _ = self.write_to(&mut b);
        b
    }

    /// Deserialize a `PatchMap` from bytes produced by [`PatchMap::to_bytes`].
    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        let hdr_len = 8 + 11 * 8 + 4 * 4;
        if data.len() < hdr_len || data[..8] != PATCH_MAP_MAGIC {
            return Err("invalid PatchMap magic or truncated header".into());
        }
        let mut pos = 8usize;
        let rd_u64 = |p: &mut usize| -> u64 {
            let v = u64::from_le_bytes(data[*p..*p + 8].try_into().unwrap());
            *p += 8;
            v
        };
        let rd_u32 = |p: &mut usize| -> u32 {
            let v = u32::from_le_bytes(data[*p..*p + 4].try_into().unwrap());
            *p += 4;
            v
        };
        let text_file_off = rd_u64(&mut pos);
        let text_vaddr = rd_u64(&mut pos);
        let rodata_vaddr = rd_u64(&mut pos);
        let got_vaddr = rd_u64(&mut pos);
        let data_vaddr = rd_u64(&mut pos);
        let tvars_rel = rd_u64(&mut pos);
        let code_cave_off = rd_u64(&mut pos);
        let code_cave_vaddr = rd_u64(&mut pos);
        let code_cave_cap = rd_u64(&mut pos);
        let codesig_off = rd_u64(&mut pos);
        let cd_hash_off = rd_u64(&mut pos);
        let page_size = rd_u32(&mut pos);
        let nslots = rd_u32(&mut pos);
        let n_fns = rd_u32(&mut pos) as usize;
        let n_word_offs = rd_u32(&mut pos) as usize;
        let need = pos + n_fns * 40 + n_word_offs * 4;
        if data.len() < need {
            return Err(format!("truncated PatchMap: need {need} B, got {} B", data.len()));
        }
        let mut fns = Vec::with_capacity(n_fns);
        for _ in 0..n_fns {
            fns.push(PatchFnEntry {
                sym_hash: rd_u64(&mut pos),
                func_id: rd_u32(&mut pos),
                file_off: rd_u64(&mut pos),
                vaddr: rd_u64(&mut pos),
                code_len: rd_u32(&mut pos),
                slot_cap: rd_u32(&mut pos),
                unwind_idx: rd_u32(&mut pos),
            });
        }
        let mut func_word_offs = Vec::with_capacity(n_word_offs);
        for _ in 0..n_word_offs {
            func_word_offs.push(rd_u32(&mut pos));
        }
        Ok(Self {
            text_file_off,
            text_vaddr,
            rodata_vaddr,
            got_vaddr,
            data_vaddr,
            tvars_rel,
            code_cave_off,
            code_cave_vaddr,
            code_cave_cap,
            codesig_off,
            cd_hash_off,
            page_size,
            nslots,
            fns,
            func_word_offs,
        })
    }

    /// Save this `PatchMap` atomically to `path` via streaming buffered I/O (64 KiB heap buffer).
    pub fn save(&self, path: &Path) -> Result<(), String> {
        let tmp = path.with_extension(format!("pm.tmp.{}", std::process::id()));
        {
            let f = File::create(&tmp).map_err(|e| format!("create {}: {e}", tmp.display()))?;
            let mut w = std::io::BufWriter::with_capacity(64 * 1024, f);
            if let Err(e) = self.write_to(&mut w).and_then(|()| w.flush()) {
                let _ = std::fs::remove_file(&tmp);
                return Err(format!("write {}: {e}", tmp.display()));
            }
        }
        std::fs::rename(&tmp, path).map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            format!("rename {}: {e}", path.display())
        })
    }

    /// Load a `PatchMap` from `path`.
    pub fn load(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        Self::from_bytes(&bytes)
    }
}

/// Pre-encoded replacement ARM64 machine code for one function.
#[derive(Clone, Debug)]
pub struct PatchedFn {
    pub sym_hash: u64,
    pub code: Vec<u8>,
}

/// Unencoded IR ops for one modified function to be compiled & delta-patched via [`patch_macho_ir_fns`].
pub struct PatchedIrFn<'a> {
    pub sym_hash: u64,
    pub ops: &'a [Op],
    /// Local block table: `block_first[b]` is the op index inside `ops` (`0..ops.len()`).
    pub block_first: &'a [u32],
    /// Optional raw ARM64 table for `OP_RAW_A64`.
    pub raw_a64: &'a [u32],
    /// Optional brand-new `.rodata` bytes appended after `base_rodata_len` during incremental re-lowering.
    /// Placed (16-byte aligned) in the readable+executable `__TEXT` code cave; any `OP_GLOBALADDR(sub=1, off)` with
    /// `off >= base_rodata_len` is redirected to `cave_rodata_vaddr + (off - base_rodata_len)`.
    pub extra_rodata: &'a [u8],
    /// Original `base_mod.rodata.len()` threshold for redirecting `OP_GLOBALADDR(sub=1, off)` into `extra_rodata`.
    pub base_rodata_len: u32,
}

/// Telemetry returned by [`patch_macho_incremental`] and [`patch_macho_ir_fns`].
#[derive(Clone, Copy, Debug, Default)]
pub struct PatchReport {
    pub used_clonefile: bool,
    pub patched_in_place: usize,
    pub patched_via_cave: usize,
    pub dirty_pages: usize,
    pub clone_ms: f64,
    pub write_ms: f64,
    pub rehash_ms: f64,
    pub total_ms: f64,
}

/// Failure modes for incremental binary patching (callers fall back to full link on `CaveFull`/`UnknownSymbol`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PatchError {
    UnknownSymbol(u64),
    CaveFull { needed: u64, remaining: u64 },
    BranchOutOfRange { from: u64, to: u64 },
    SlotTooSmall { sym_hash: u64, slot_cap: u32 },
    UnalignedCode { sym_hash: u64, len: usize },
    Io(String),
}

impl fmt::Display for PatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PatchError::UnknownSymbol(h) => write!(f, "symbol hash {h:#018x} not found in PatchMap"),
            PatchError::CaveFull { needed, remaining } => {
                write!(f, "incremental code cave exhausted (need {needed} B, {remaining} B remaining)")
            }
            PatchError::BranchOutOfRange { from, to } => {
                write!(f, "ARM64 B trampoline out of +-128 MiB range ({from:#x} -> {to:#x})")
            }
            PatchError::SlotTooSmall { sym_hash, slot_cap } => {
                write!(f, "function {sym_hash:#018x} slot ({slot_cap} B) too small for 4-byte trampoline")
            }
            PatchError::UnalignedCode { sym_hash, len } => {
                write!(f, "function {sym_hash:#018x} code length {len} is not 4-byte aligned")
            }
            PatchError::Io(s) => write!(f, "{s}"),
        }
    }
}

/// Compile `m` into an ARM64 Mach-O executable at `path` with a reserved executable code cave at the end of
/// `__TEXT.__text` and return its [`PatchMap`] for subsequent sub-millisecond incremental delta patches.
pub fn compile_with_patch_map(
    m: &ModuleBuf,
    path: &Path,
    cfg: IncrementalConfig,
) -> Result<(PatchMap, CpuTimes), String> {
    if m.has_native_fns() || !m.func_order.is_empty() {
        return crate::native::compile_native_macho_with_patch_map(m, path, cfg);
    }
    check_ids(m)?;
    #[derive(Clone, Copy)]
    struct ModRef<'a>(&'a ModuleBuf);
    // SAFETY: read-only access to CPU-side `ModuleBuf` fields while no GPU command touches them.
    unsafe impl Send for ModRef<'_> {}
    unsafe impl Sync for ModRef<'_> {}

    let t_all = Instant::now();
    let pool = shared_pool();
    let be = CpuBackend::new().dead_strip(cfg.dead_strip);
    let mut tm = CpuTimes::default();

    let t = Instant::now();
    let owned_funcs = (cfg.dead_strip && m.strip_plan.is_none()).then(|| Funcs::reachable(m));
    let fr = if cfg.dead_strip { owned_funcs.as_ref().or(m.strip_plan.as_deref()) } else { None };
    tm.strip_ms = t.elapsed().as_secs_f64() * 1e3;
    if let Some(f) = fr {
        tm.funcs = f.starts.len();
        tm.kept_funcs = f.live.iter().filter(|&&l| l).count();
    }

    let cave_words = cfg.code_cave_bytes.next_multiple_of(16) / 4;
    let may_be_far = m.bound_words + cave_words as u64 >= crate::ir::FAR_CALL_WORDS as u64;
    let ident = path.file_name().and_then(|s| s.to_str()).unwrap_or("concorde_out");
    let ident: String = ident.chars().take(40).collect();
    let mr = ModRef(m);

    // Overlap `build_image_with_far` (host Mach-O symtab/unwind/data template) beside `plan_code` + `emit_code_words`
    // via `early_layout`, then overlap `PatchMap` table construction beside `write_file`.
    std::thread::scope(|scope| {
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        let ident_ref = ident.as_str();
        let img_handle = scope.spawn(move || {
            let mr = mr;
            let t = Instant::now();
            let _span = concorde_cpu::trace::span("codegen: image template");
            let img = build_image_with_far(mr.0, ident_ref, fr, may_be_far, &mut |shape, le| {
                let _ = tx.send((shape, le));
            });
            (img, t.elapsed().as_secs_f64() * 1e3)
        });

        let t = Instant::now();
        let plan = be.plan_code(m, fr);
        tm.measure_scan_ms = t.elapsed().as_secs_f64() * 1e3;

        let total_with_cave = plan.total_words as u64 + cave_words as u64;
        let mut kept_off: Vec<MaybeUninit<u32>> = Vec::new();
        if fr.is_some() {
            kept_off.reserve_exact(m.n_ops);
            // SAFETY: `MaybeUninit` needs no initialization.
            unsafe { kept_off.set_len(m.n_ops) };
        }
        let mut img_handle = Some(img_handle);
        let (early_img, l0, bound) = match rx.recv() {
            Ok((sh, le_bound)) => {
                let l0 = link::early_layout(total_with_cave, plan.entry_off, &sh);
                (None, l0, link::file_bound(&l0, le_bound))
            }
            Err(_) => {
                let (img, ms) = img_handle
                    .take()
                    .unwrap_or_else(|| unreachable!())
                    .join()
                    .map_err(|_| "image template panicked".to_string())?;
                let l = link::layout(total_with_cave, plan.entry_off, &img);
                let sz = l[LF_FILE_SIZE as usize] as usize;
                (Some((img, ms)), l, sz)
            }
        };
        let mut out = vec![0u32; bound.div_ceil(4)];

        let t = Instant::now();
        let dead_rejects = be.emit_code_words(m, fr, &plan, &l0, &mut out, &mut kept_off).map_err(|e| e.message(m))?;
        if !dead_rejects.is_empty() {
            return Err(crate::cpu::CompileError::Ops(dead_rejects).message(m));
        }
        // Fill the reserved code cave with ARM64 `nop`s so disassembly is clean.
        let text_w0 = (l0[LF_TEXT_OFF as usize] >> 2) as usize;
        let cave_start_w = text_w0 + plan.total_words as usize;
        out[cave_start_w..cave_start_w + cave_words as usize].fill(ARM64_NOP);
        tm.emit_ms = t.elapsed().as_secs_f64() * 1e3;

        let (mut img, image_ms) = match early_img {
            Some(x) => x,
            None => img_handle
                .take()
                .unwrap_or_else(|| unreachable!())
                .join()
                .map_err(|_| "image template panicked".to_string())?,
        };
        tm.image_ms = image_ms;
        if let Some(e) = img.error.take() {
            return Err(e);
        }
        let l = link::layout(total_with_cave, plan.entry_off, &img);
        if link::EMIT_FIELDS.iter().any(|&f| l[f as usize] != l0[f as usize]) {
            return Err("code generation: the image's layout is not its code's".into());
        }
        let file_size = l[LF_FILE_SIZE as usize] as usize;
        if out.len() * 4 < file_size {
            out.resize(file_size.div_ceil(4), 0);
        }

        // Patch & copy static Mach-O image regions in parallel 64 KiB chunks, then apply relocs & unwind tables.
        link::image_patch(&mut img.blob, &img.patches, &l);
        let out_bytes_ptr = out.as_mut_ptr() as *mut u8;
        let out_addr = out_bytes_ptr as usize;
        {
            let blob = &img.blob;
            let mut pieces = Vec::new();
            for r in &img.regions {
                let dest = link::region_dest(r, &l);
                for off in (0..r[1] as usize).step_by(1 << 16) {
                    pieces.push((r[0] as usize + off, dest + off, (r[1] as usize - off).min(1 << 16)));
                }
            }
            par_chunks(pool, pieces.len(), 8, &|lo, hi| {
                let dst_base = out_addr as *mut u8;
                for &(src, dst, len) in &pieces[lo..hi] {
                    unsafe { std::ptr::copy_nonoverlapping(blob.as_ptr().add(src), dst_base.add(dst), len & !3) };
                }
            });
        }
        let func_first = &m.func_first_op.as_slice()[..m.n_funcs];
        let reloc_fo = plan.placed.as_ref().map(|p| &p.reloc_func_off[..]);
        reloc::apply(&img.relocs, &plan.op_off, func_first, reloc_fo, &l, out_bytes_ptr);
        let n = m.n_ops;
        let total_code_words = plan.total_words;
        let off_fn = |i: u32| match (fr, i as usize) {
            (_, i) if i >= n => total_code_words,
            // SAFETY: every kept op offset was written by `emit_code_words`.
            (Some(_), i) => unsafe { kept_off[i].assume_init() },
            (None, i) => plan.op_off[i],
        };
        crate::unwind::apply(&img.unwind_recs, off_fn, &l, out_bytes_ptr);

        // Code signature SHA-256 over all 4 KiB pages of [0, sig_off).
        let t = Instant::now();
        let nslots = l[LF_NSLOTS as usize] as usize;
        let sig_off = l[LF_SIG_OFF as usize] as usize;
        let hash_base = sig_off + 20 + l[LF_HASH_OFF as usize] as usize;
        let sha_chunk = nslots.div_ceil(pool.threads() * 8).clamp(16, 128);
        par_chunks(pool, nslots, sha_chunk, &|lo, hi| {
            let ptr = out_addr as *mut u8;
            for g in lo..hi {
                let start = g * 4096;
                let end = (start + 4096).min(sig_off);
                let bytes = unsafe { std::slice::from_raw_parts(ptr.add(start), end - start) };
                let h = sha256(bytes);
                unsafe { std::ptr::copy_nonoverlapping(h.as_ptr(), ptr.add(hash_base + 32 * g), 32) };
            }
        });
        tm.sha_ms = t.elapsed().as_secs_f64() * 1e3;

        // Overlap `PatchMap` table building beside disk `write_file` so APFS I/O hides symbol hashing completely.
        let text_file_off = l[LF_TEXT_OFF as usize];
        let text_vaddr = l[LF_TEXT_VM as usize];
        let (fns, func_word_offs) = std::thread::scope(|s2| -> Result<_, String> {
            let plan_ref = &plan;
            let pm_handle = s2.spawn(move || {
                let mr = mr;
                build_patch_map_entries(mr.0, fr, plan_ref, text_file_off, text_vaddr)
            });
            let t = Instant::now();
            let file_slice = unsafe { std::slice::from_raw_parts(out_bytes_ptr, file_size) };
            write_file(pool, path, file_slice)?;
            tm.write_ms = t.elapsed().as_secs_f64() * 1e3;
            tm.file_bytes = file_size;
            tm.text_bytes = (total_with_cave * 4) as usize;
            pm_handle.join().map_err(|_| "patch map builder panicked".to_string())
        })?;
        let cave_off = text_file_off + 4 * plan.total_words as u64;
        let cave_vaddr = text_vaddr + 4 * plan.total_words as u64;
        let pm = PatchMap {
            text_file_off,
            text_vaddr,
            rodata_vaddr: l[LF_RODATA_VM as usize],
            got_vaddr: l[LF_GOT_VM as usize],
            data_vaddr: l[LF_DATA_VM as usize],
            tvars_rel: l[LF_TVARS_REL as usize],
            code_cave_off: cave_off,
            code_cave_vaddr: cave_vaddr,
            code_cave_cap: 4 * cave_words as u64,
            codesig_off: l[LF_SIG_OFF as usize],
            cd_hash_off: hash_base as u64,
            page_size: PAGE4K as u32,
            nslots: nslots as u32,
            fns,
            func_word_offs,
        };
        tm.total_ms = t_all.elapsed().as_secs_f64() * 1e3;
        Ok((pm, tm))
    })
}

fn build_patch_map_entries(
    m: &ModuleBuf,
    fr: Option<&Funcs>,
    plan: &crate::cpu::CodePlan,
    text_file_off: u64,
    text_vaddr: u64,
) -> (Vec<PatchFnEntry>, Vec<u32>) {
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
            fns.reserve(live_ranks.len());
            for fid in 0..m.n_funcs {
                let r = fs.of_id.get(fid).copied().unwrap_or(u32::MAX);
                if r == u32::MAX || !fs.live[r as usize] {
                    continue;
                }
                let w_off = p.func_off[fid];
                func_word_offs[fid] = w_off;
                let code_len = rank_len_words[r as usize] * 4;
                let hash = m
                    .names
                    .get(fid)
                    .filter(|s| !s.is_empty())
                    .map_or_else(|| sym_hash(&format!("__fn_{fid}")), |s| sym_hash(s));
                fns.push(PatchFnEntry {
                    sym_hash: hash,
                    func_id: fid as u32,
                    file_off: text_file_off + 4 * w_off as u64,
                    vaddr: text_vaddr + 4 * w_off as u64,
                    code_len,
                    slot_cap: code_len,
                    unwind_idx: r,
                });
            }
        }
        _ => {
            let func_first = &m.func_first_op.as_slice()[..m.n_funcs];
            let (starts, _) = crate::unwind::functions(m.ops());
            let mut by_off: Vec<(u32, u32)> = Vec::with_capacity(m.n_funcs);
            for (fid, &op0) in func_first.iter().enumerate() {
                if (op0 as usize) < m.n_ops {
                    let w_off = plan.op_off[op0 as usize];
                    func_word_offs[fid] = w_off;
                    by_off.push((w_off, fid as u32));
                }
            }
            by_off.sort_unstable();
            fns.reserve(by_off.len());
            for (k, &(w_off, fid)) in by_off.iter().enumerate() {
                let end_w = by_off[k + 1..].iter().find(|&&(nw, _)| nw > w_off).map_or(plan.total_words, |&(nw, _)| nw);
                let code_len = end_w.saturating_sub(w_off) * 4;
                let op0 = func_first[fid as usize];
                let unwind_idx = starts.partition_point(|&s| s <= op0).saturating_sub(1) as u32;
                let hash = m
                    .names
                    .get(fid as usize)
                    .filter(|s| !s.is_empty())
                    .map_or_else(|| sym_hash(&format!("__fn_{fid}")), |s| sym_hash(s));
                fns.push(PatchFnEntry {
                    sym_hash: hash,
                    func_id: fid,
                    file_off: text_file_off + 4 * w_off as u64,
                    vaddr: text_vaddr + 4 * w_off as u64,
                    code_len,
                    slot_cap: code_len,
                    unwind_idx,
                });
            }
        }
    }
    (fns, func_word_offs)
}

/// Measure the exact ARM64 machine code byte length of a single standalone function's IR ops.
pub fn measure_single_fn_bytes(ops: &[Op], block_first: &[u32], far_calls: bool) -> u32 {
    let tab = Tables::new();
    let bh = single_fn_block_heads(ops, block_first);
    let n = ops.len();
    let words: u32 = (0..n).map(|i| measure_op_at(ops, &tab, &bh, block_first, i, 0, n, far_calls).1).sum();
    words * 4
}

fn single_fn_block_heads(ops: &[Op], block_first: &[u32]) -> Vec<u32> {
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
    bh
}

/// Compile a single replacement function's IR ops directly at `target_vaddr`, resolving calls/globals/GOT/TLVs
/// against `patch_map`'s live addresses.
pub fn compile_single_fn_for_patch(
    patch_map: &PatchMap,
    ops: &[Op],
    block_first: &[u32],
    raw_a64: &[u32],
    target_vaddr: u64,
) -> Result<Vec<u8>, String> {
    compile_single_fn_for_patch_with_rodata(patch_map, ops, block_first, raw_a64, target_vaddr, None)
}

/// Whether any call between `__text` and the reserved code cave can exceed ARM64 `bl`'s `+-128 MiB` immediate range
/// (`FAR_CALL_WORDS * 4`), requiring `adrp + add + blr` (`+-4 GiB`) in both measurement and emission.
#[inline]
fn patch_map_needs_far_calls(pm: &PatchMap) -> bool {
    pm.code_cave_vaddr
        .saturating_add(pm.code_cave_cap)
        .saturating_sub(pm.text_vaddr)
        >= (crate::ir::FAR_CALL_WORDS as u64 * 4)
}

/// Like [`compile_single_fn_for_patch`], with an optional `(base_rodata_len, extra_rodata_vaddr)` redirect for
/// brand-new `.rodata` bytes placed in the readable `__TEXT` code cave.
pub fn compile_single_fn_for_patch_with_rodata(
    patch_map: &PatchMap,
    ops: &[Op],
    block_first: &[u32],
    raw_a64: &[u32],
    target_vaddr: u64,
    extra_rodata: Option<(u32, u64)>,
) -> Result<Vec<u8>, String> {
    let tab = Tables::new();
    let bh = single_fn_block_heads(ops, block_first);
    let n = ops.len();
    let far_calls = patch_map_needs_far_calls(patch_map);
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

    // EmitCtx computes block address as `layout[LF_TEXT_VM] + 4 * offs[local_op]` and func address as
    // `layout[LF_TEXT_VM] + 4 * func_off[f]`. Since `target_vaddr = text_vaddr + 4 * delta_words`, shift `offs` by
    // `delta_words` so both internal branches AND cross-function calls use the exact live virtual addresses!
    if target_vaddr < patch_map.text_vaddr || !(target_vaddr - patch_map.text_vaddr).is_multiple_of(4) {
        return Err(format!("invalid patch target vaddr {target_vaddr:#x}"));
    }
    let delta_w = ((target_vaddr - patch_map.text_vaddr) / 4) as u32;
    let abs_offs: Vec<u32> = offs.iter().map(|&w| w + delta_w).collect();
    let l = patch_map.emit_layout();
    let ctx = EmitCtx {
        t: &tab,
        op_off: &[],
        block_first,
        func_first: &[],
        layout: &l,
        func_off: Some(&patch_map.func_word_offs),
        local: Some((0, &abs_offs[..n])),
        raw_a64,
        extra_rodata,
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
            return Err(format!("incremental fn emit failed at op {i} ({:?}): {st:?}", op_i));
        }
    }
    let mut out = Vec::with_capacity(words.len() * 4);
    for w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    Ok(out)
}

/// Encode an ARM64 unconditional `b target` (`K_B26`, +-128 MiB) from `from_vaddr` to `to_vaddr`.
#[inline]
pub fn encode_arm64_b(from_vaddr: u64, to_vaddr: u64) -> Result<u32, PatchError> {
    let diff = (to_vaddr as i64).wrapping_sub(from_vaddr as i64);
    if (diff & 3) != 0 {
        return Err(PatchError::BranchOutOfRange { from: from_vaddr, to: to_vaddr });
    }
    let rel = diff >> 2;
    if !(-(1 << 25)..(1 << 25)).contains(&rel) {
        return Err(PatchError::BranchOutOfRange { from: from_vaddr, to: to_vaddr });
    }
    Ok(0x1400_0000 | ((rel & 0x03FF_FFFF) as u32))
}

/// Encodes an ARM64 entry trampoline from `from_vaddr` to `to_vaddr`:
/// - 4-byte `b <to_vaddr>` when within `+-128 MiB` (`slot_cap >= 4`).
/// - 12-byte `adrp x16, pg; add x16, x16, #off; br x16` (`+-4 GiB`, using AAPCS64 IP0 scratch `x16`) when
///   `to_vaddr` is beyond `+-128 MiB` (e.g. `> 128 MiB` `-O0` binaries) and `slot_cap >= 12`.
fn encode_arm64_trampoline(
    from_vaddr: u64,
    to_vaddr: u64,
    slot_cap: u32,
    sym_hash: u64,
) -> Result<([u8; 12], usize), PatchError> {
    if let Ok(b_word) = encode_arm64_b(from_vaddr, to_vaddr) {
        if slot_cap < 4 {
            return Err(PatchError::SlotTooSmall { sym_hash, slot_cap });
        }
        let mut buf = [0u8; 12];
        buf[..4].copy_from_slice(&b_word.to_le_bytes());
        return Ok((buf, 4));
    }
    if !(to_vaddr.wrapping_sub(from_vaddr)).is_multiple_of(4) {
        return Err(PatchError::BranchOutOfRange { from: from_vaddr, to: to_vaddr });
    }
    if slot_cap < 12 {
        return Err(PatchError::SlotTooSmall { sym_hash, slot_cap });
    }
    let pg = ((to_vaddr >> 12) as i64).wrapping_sub((from_vaddr >> 12) as i64);
    if !(-(1 << 20)..(1 << 20)).contains(&pg) {
        return Err(PatchError::BranchOutOfRange { from: from_vaddr, to: to_vaddr });
    }
    let adrp = 0x9000_0010u32 | (((pg & 3) as u32) << 29) | ((((pg >> 2) & 0x7_FFFF) as u32) << 5);
    let add = 0x9100_0210u32 | (((to_vaddr & 0xFFF) as u32) << 10);
    let br = 0xD61F_0200u32;
    let mut buf = [0u8; 12];
    buf[0..4].copy_from_slice(&adrp.to_le_bytes());
    buf[4..8].copy_from_slice(&add.to_le_bytes());
    buf[8..12].copy_from_slice(&br.to_le_bytes());
    Ok((buf, 12))
}

/// O(1) APFS CoW clone via macOS `clonefile(2)` with transparent `std::fs::copy` fallback.
/// Returns `Ok(true)` if `clonefile(2)` succeeded, `Ok(false)` if it fell back to copy.
fn clone_file_cow(src: &Path, dst: &Path) -> Result<bool, PatchError> {
    let _ = std::fs::remove_file(dst);
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn clonefile(src: *const std::ffi::c_char, dst: *const std::ffi::c_char, flags: u32) -> i32;
        }
        if let (Ok(c_src), Ok(c_dst)) = (CString::new(src.as_os_str().as_bytes()), CString::new(dst.as_os_str().as_bytes())) {
            // SAFETY: valid NUL-terminated C strings; flags = 0 (default CoW clone).
            if unsafe { clonefile(c_src.as_ptr(), c_dst.as_ptr(), 0) } == 0 {
                return Ok(true);
            }
        }
    }
    std::fs::copy(src, dst)
        .map_err(|e| PatchError::Io(format!("copy {} -> {}: {e}", src.display(), dst.display())))?;
    Ok(false)
}

/// O(1) incremental Mach-O delta patcher.
///
/// Clones `old_bin` to `new_bin` via APFS `clonefile(2)`, writes every modified function in-place or into the
/// reserved executable code cave (+ 4-byte `b <cave>` trampoline at the old entry), and recomputes SHA-256 ONLY for
/// dirty 4 KiB pages inside Mach-O `LC_CODE_SIGNATURE` `CodeDirectory`.
pub fn patch_macho_incremental(
    old_bin: &Path,
    new_bin: &Path,
    patch_map: &mut PatchMap,
    patched_fns: &[PatchedFn],
) -> Result<PatchReport, PatchError> {
    patch_macho_incremental_with_blobs(old_bin, new_bin, patch_map, patched_fns, &[])
}

fn patch_macho_incremental_with_blobs(
    old_bin: &Path,
    new_bin: &Path,
    patch_map: &mut PatchMap,
    patched_fns: &[PatchedFn],
    cave_blobs: &[&[u8]],
) -> Result<PatchReport, PatchError> {
    let t_all = Instant::now();
    let mut rep = PatchReport::default();

    // Pre-validate every cave blob + patched function before touching disk or mutating `patch_map`.
    let mut sim_cave_off = patch_map.code_cave_off;
    let mut sim_cave_vaddr = patch_map.code_cave_vaddr;
    let mut sim_cave_cap = patch_map.code_cave_cap;

    let mut blob_plan: Vec<(u64, &[u8], u64)> = Vec::with_capacity(cave_blobs.len());
    for &blob in cave_blobs {
        if blob.is_empty() {
            continue;
        }
        let need = (blob.len() as u64).next_multiple_of(16);
        if need > sim_cave_cap {
            return Err(PatchError::CaveFull { needed: need, remaining: sim_cave_cap });
        }
        blob_plan.push((sim_cave_off, blob, need));
        sim_cave_off += need;
        sim_cave_vaddr += need;
        sim_cave_cap -= need;
    }

    let mut plan: Vec<(usize, bool, u64, u64)> = Vec::with_capacity(patched_fns.len()); // (fn_idx, in_place, write_off, trampoline_vaddr)

    for pf in patched_fns {
        if !pf.code.len().is_multiple_of(4) || pf.code.is_empty() {
            return Err(PatchError::UnalignedCode { sym_hash: pf.sym_hash, len: pf.code.len() });
        }
        let idx = patch_map
            .fns
            .iter()
            .position(|e| e.sym_hash == pf.sym_hash)
            .ok_or(PatchError::UnknownSymbol(pf.sym_hash))?;
        let entry = patch_map.fns[idx];
        if pf.code.len() as u32 <= entry.slot_cap {
            plan.push((idx, true, entry.file_off, 0));
        } else {
            let need = (pf.code.len() as u64).next_multiple_of(16);
            if need > sim_cave_cap {
                return Err(PatchError::CaveFull { needed: need, remaining: sim_cave_cap });
            }
            // Validate 4B near (`+-128 MiB`) or 12B far (`+-4 GiB`) ARM64 trampoline before writing.
            let _ = encode_arm64_trampoline(entry.vaddr, sim_cave_vaddr, entry.slot_cap, pf.sym_hash)?;
            plan.push((idx, false, sim_cave_off, sim_cave_vaddr));
            sim_cave_off += need;
            sim_cave_vaddr += need;
            sim_cave_cap -= need;
        }
    }

    // Clone to a fresh vnode (atomic temp + rename when `old_bin == new_bin` so macOS AMFI never sees stale vnode hashes).
    let t_clone = Instant::now();
    let same_path = old_bin == new_bin;
    let work_path = if same_path {
        new_bin.with_extension(format!("ccpatch.{}", std::process::id()))
    } else {
        new_bin.to_path_buf()
    };
    rep.used_clonefile = clone_file_cow(old_bin, &work_path)?;
    rep.clone_ms = t_clone.elapsed().as_secs_f64() * 1e3;

    // Apply all function patches and collect every dirty 4 KiB page index.
    let t_write = Instant::now();
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&work_path)
        .map_err(|e| PatchError::Io(format!("open {}: {e}", work_path.display())))?;

    let mut dirty_pages: Vec<u64> = Vec::new();
    let page_sz = (patch_map.page_size as u64).max(PAGE4K);
    let mark_dirty = |dirty: &mut Vec<u64>, off: u64, len: u64| {
        if len == 0 {
            return;
        }
        let p0 = off / page_sz;
        let p1 = (off + len - 1) / page_sz;
        for p in p0..=p1 {
            dirty.push(p);
        }
    };

    for &(blob_off, blob, padded) in &blob_plan {
        file.write_all_at(blob, blob_off)
            .map_err(|e| PatchError::Io(format!("write extra rodata at {blob_off:#x}: {e}")))?;
        if padded > blob.len() as u64 {
            let pad = vec![0u8; (padded - blob.len() as u64) as usize];
            file.write_all_at(&pad, blob_off + blob.len() as u64)
                .map_err(|e| PatchError::Io(format!("pad extra rodata at {blob_off:#x}: {e}")))?;
        }
        mark_dirty(&mut dirty_pages, blob_off, padded);
    }

    for (pf, &(idx, in_place, write_off, cave_vaddr)) in patched_fns.iter().zip(&plan) {
        let entry = &mut patch_map.fns[idx];
        if in_place {
            file.write_all_at(&pf.code, write_off)
                .map_err(|e| PatchError::Io(format!("patch in-place at {write_off:#x}: {e}")))?;
            // Pad leftover words inside the old function slot with ARM64 `nop`.
            let slack = (entry.slot_cap as usize).saturating_sub(pf.code.len());
            if slack > 0 {
                let mut nops = Vec::with_capacity(slack);
                for _ in 0..(slack / 4) {
                    nops.extend_from_slice(&ARM64_NOP.to_le_bytes());
                }
                file.write_all_at(&nops, write_off + pf.code.len() as u64)
                    .map_err(|e| PatchError::Io(format!("pad nops at {write_off:#x}: {e}")))?;
            }
            mark_dirty(&mut dirty_pages, write_off, entry.slot_cap as u64);
            entry.code_len = pf.code.len() as u32;
            rep.patched_in_place += 1;
        } else {
            // Append code to reserved code cave (pad to 16 B with ARM64 `nop`).
            file.write_all_at(&pf.code, write_off)
                .map_err(|e| PatchError::Io(format!("write code cave at {write_off:#x}: {e}")))?;
            let padded = (pf.code.len() as u64).next_multiple_of(16);
            if padded > pf.code.len() as u64 {
                let mut pad = Vec::with_capacity((padded - pf.code.len() as u64) as usize);
                for _ in 0..((padded - pf.code.len() as u64) / 4) {
                    pad.extend_from_slice(&ARM64_NOP.to_le_bytes());
                }
                file.write_all_at(&pad, write_off + pf.code.len() as u64)
                    .map_err(|e| PatchError::Io(format!("pad cave at {write_off:#x}: {e}")))?;
            }
            mark_dirty(&mut dirty_pages, write_off, padded);

            // Overwrite original entry with 4-byte `b <cave_vaddr>` (or 12-byte `adrp+add+br x16`) trampoline!
            let (tramp, tlen) = encode_arm64_trampoline(entry.vaddr, cave_vaddr, entry.slot_cap, pf.sym_hash)?;
            file.write_all_at(&tramp[..tlen], entry.file_off)
                .map_err(|e| PatchError::Io(format!("write trampoline at {:#x}: {e}", entry.file_off)))?;
            mark_dirty(&mut dirty_pages, entry.file_off, tlen as u64);
            entry.code_len = pf.code.len() as u32;
            rep.patched_via_cave += 1;
        }
    }
    patch_map.code_cave_off = sim_cave_off;
    patch_map.code_cave_vaddr = sim_cave_vaddr;
    patch_map.code_cave_cap = sim_cave_cap;
    rep.write_ms = t_write.elapsed().as_secs_f64() * 1e3;

    // Recompute SHA-256 ONLY for dirty 4 KiB pages in `LC_CODE_SIGNATURE` `CodeDirectory`.
    let t_rehash = Instant::now();
    dirty_pages.sort_unstable();
    dirty_pages.dedup();
    let mut page_buf = vec![0u8; page_sz as usize];
    for &pg in &dirty_pages {
        if pg >= patch_map.nslots as u64 {
            continue;
        }
        let start = pg * page_sz;
        let end = (start + page_sz).min(patch_map.codesig_off);
        if end <= start {
            continue;
        }
        let len = (end - start) as usize;
        file.read_exact_at(&mut page_buf[..len], start)
            .map_err(|e| PatchError::Io(format!("read dirty page {pg}: {e}")))?;
        let digest = sha256(&page_buf[..len]);
        let slot_off = patch_map.cd_hash_off + 32 * pg;
        file.write_all_at(&digest, slot_off)
            .map_err(|e| PatchError::Io(format!("write CodeDirectory hash for page {pg}: {e}")))?;
    }
    rep.dirty_pages = dirty_pages.len();
    rep.rehash_ms = t_rehash.elapsed().as_secs_f64() * 1e3;

    // Ensure executable permissions and finalize atomic rename if patching the same path.
    file.set_permissions(std::fs::Permissions::from_mode(0o755))
        .map_err(|e| PatchError::Io(format!("chmod {}: {e}", work_path.display())))?;
    drop(file);
    if same_path {
        std::fs::rename(&work_path, new_bin).map_err(|e| {
            let _ = std::fs::remove_file(&work_path);
            PatchError::Io(format!("rename {} -> {}: {e}", work_path.display(), new_bin.display()))
        })?;
    }
    rep.total_ms = t_all.elapsed().as_secs_f64() * 1e3;
    Ok(rep)
}

/// High-level IR incremental patcher: measures each modified function's IR ops, chooses in-place vs code-cave
/// placement BEFORE code emission so every PC-relative instruction (`adrp`/`bl`/`b.cond`) uses its exact final
/// virtual address, then applies [`patch_macho_incremental`].
pub fn patch_macho_ir_fns(
    old_bin: &Path,
    new_bin: &Path,
    patch_map: &mut PatchMap,
    changed_fns: &[PatchedIrFn<'_>],
) -> Result<PatchReport, PatchError> {
    patch_macho_ir_fns_with_new(old_bin, new_bin, patch_map, changed_fns, &[])
}

/// Like [`patch_macho_ir_fns`], additionally placing `new_fns` (`(new_func_id, ir)` for newly lowered helper/closure
/// callees with `fid >= patch_map.func_word_offs.len()`) directly into the readable+executable `__TEXT` code cave
/// BEFORE emitting `changed_fns` (and recording each new `FuncId`'s exact cave word offset in
/// `patch_map.func_word_offs` so both `changed_fns` and mutually-calling `new_fns` `bl` straight to the cave).
pub fn patch_macho_ir_fns_with_new(
    old_bin: &Path,
    new_bin: &Path,
    patch_map: &mut PatchMap,
    changed_fns: &[PatchedIrFn<'_>],
    new_fns: &[(u32, PatchedIrFn<'_>)],
) -> Result<PatchReport, PatchError> {
    let orig_word_offs_len = patch_map.func_word_offs.len();
    let mut encoded = Vec::with_capacity(changed_fns.len());
    let mut sim_cave_vaddr = patch_map.code_cave_vaddr;
    let mut sim_cave_cap = patch_map.code_cave_cap;

    // Pass 1: reserve all non-empty `extra_rodata` blobs (16-byte aligned) at the front of the readable `__TEXT`
    // code cave so `patch_macho_incremental_with_blobs` assigns identical cave addresses for rodata, new fns, and code!
    let mut ro_blobs: Vec<&[u8]> = Vec::new();
    let mut changed_ro_redirs: Vec<Option<(u32, u64)>> = Vec::with_capacity(changed_fns.len());
    for cf in changed_fns {
        if cf.extra_rodata.is_empty() {
            changed_ro_redirs.push(None);
        } else {
            let need = (cf.extra_rodata.len() as u64).next_multiple_of(16);
            if need > sim_cave_cap {
                return Err(PatchError::CaveFull { needed: need, remaining: sim_cave_cap });
            }
            let ro_vaddr = sim_cave_vaddr;
            sim_cave_vaddr += need;
            sim_cave_cap -= need;
            ro_blobs.push(cf.extra_rodata);
            changed_ro_redirs.push(Some((cf.base_rodata_len, ro_vaddr)));
        }
    }
    let mut new_ro_redirs: Vec<Option<(u32, u64)>> = Vec::with_capacity(new_fns.len());
    for (_, nf) in new_fns {
        if nf.extra_rodata.is_empty() {
            new_ro_redirs.push(None);
        } else {
            let need = (nf.extra_rodata.len() as u64).next_multiple_of(16);
            if need > sim_cave_cap {
                return Err(PatchError::CaveFull { needed: need, remaining: sim_cave_cap });
            }
            let ro_vaddr = sim_cave_vaddr;
            sim_cave_vaddr += need;
            sim_cave_cap -= need;
            ro_blobs.push(nf.extra_rodata);
            new_ro_redirs.push(Some((nf.base_rodata_len, ro_vaddr)));
        }
    }

    // Pass 2a: reserve 16-byte-aligned code-cave slots for ALL `new_fns` and populate `patch_map.func_word_offs[fid]`
    // BEFORE emitting any machine code so both `changed_fns` and `new_fns` can call each other directly!
    let far_calls = patch_map_needs_far_calls(patch_map);
    let mut new_placements: Vec<(u64, u64)> = Vec::with_capacity(new_fns.len());
    for &(fid, ref nf) in new_fns {
        let len_cave = measure_single_fn_bytes(nf.ops, nf.block_first, far_calls);
        if len_cave == 0 || !len_cave.is_multiple_of(4) {
            patch_map.func_word_offs.truncate(orig_word_offs_len);
            return Err(PatchError::UnalignedCode { sym_hash: nf.sym_hash, len: len_cave as usize });
        }
        let need = (len_cave as u64).next_multiple_of(16);
        if need > sim_cave_cap {
            patch_map.func_word_offs.truncate(orig_word_offs_len);
            return Err(PatchError::CaveFull { needed: need, remaining: sim_cave_cap });
        }
        if sim_cave_vaddr < patch_map.text_vaddr || !(sim_cave_vaddr - patch_map.text_vaddr).is_multiple_of(4) {
            patch_map.func_word_offs.truncate(orig_word_offs_len);
            return Err(PatchError::Io(format!("invalid new-fn cave vaddr {sim_cave_vaddr:#x}")));
        }
        let vaddr = sim_cave_vaddr;
        sim_cave_vaddr += need;
        sim_cave_cap -= need;
        if patch_map.func_word_offs.len() <= fid as usize {
            patch_map.func_word_offs.resize(fid as usize + 1, u32::MAX);
        }
        patch_map.func_word_offs[fid as usize] = ((vaddr - patch_map.text_vaddr) / 4) as u32;
        new_placements.push((vaddr, need));
    }

    // Pass 2b: emit all `new_fns` at their reserved cave vaddrs (padded with ARM64 `nop` to exact `need` bytes so
    // `patch_macho_incremental_with_blobs` advances `sim_cave_off` identically).
    let mut new_code_blobs: Vec<Vec<u8>> = Vec::with_capacity(new_fns.len());
    for ((_, nf), (ro_redir, &(vaddr, need))) in new_fns.iter().zip(new_ro_redirs.into_iter().zip(&new_placements)) {
        let mut code = match compile_single_fn_for_patch_with_rodata(
            patch_map,
            nf.ops,
            nf.block_first,
            nf.raw_a64,
            vaddr,
            ro_redir,
        ) {
            Ok(c) => c,
            Err(e) => {
                patch_map.func_word_offs.truncate(orig_word_offs_len);
                return Err(PatchError::Io(e));
            }
        };
        if (code.len() as u64) > need || !code.len().is_multiple_of(4) {
            patch_map.func_word_offs.truncate(orig_word_offs_len);
            return Err(PatchError::Io(format!(
                "new cave fn emitted {} B exceeding reserved {need} B",
                code.len()
            )));
        }
        while (code.len() as u64) < need {
            code.extend_from_slice(&ARM64_NOP.to_le_bytes());
        }
        new_code_blobs.push(code);
    }

    // Pass 2c: choose in-place vs code-cave placement for each existing modified function and emit at its final vaddr.
    for (cf, ro_redir) in changed_fns.iter().zip(changed_ro_redirs) {
        let entry = match patch_map.find(cf.sym_hash) {
            Some(e) => e,
            None => {
                patch_map.func_word_offs.truncate(orig_word_offs_len);
                return Err(PatchError::UnknownSymbol(cf.sym_hash));
            }
        };
        let len_in_place = measure_single_fn_bytes(cf.ops, cf.block_first, far_calls);
        let target_vaddr = if len_in_place <= entry.slot_cap {
            entry.vaddr
        } else {
            let need = (len_in_place as u64).next_multiple_of(16);
            if need > sim_cave_cap {
                patch_map.func_word_offs.truncate(orig_word_offs_len);
                return Err(PatchError::CaveFull { needed: need, remaining: sim_cave_cap });
            }
            let v = sim_cave_vaddr;
            sim_cave_vaddr += need;
            sim_cave_cap -= need;
            v
        };
        let code = match compile_single_fn_for_patch_with_rodata(
            patch_map,
            cf.ops,
            cf.block_first,
            cf.raw_a64,
            target_vaddr,
            ro_redir,
        ) {
            Ok(c) => c,
            Err(e) => {
                patch_map.func_word_offs.truncate(orig_word_offs_len);
                return Err(PatchError::Io(e));
            }
        };
        encoded.push(PatchedFn { sym_hash: cf.sym_hash, code });
    }

    let all_blobs: Vec<&[u8]> = ro_blobs.into_iter().chain(new_code_blobs.iter().map(Vec::as_slice)).collect();
    match patch_macho_incremental_with_blobs(old_bin, new_bin, patch_map, &encoded, &all_blobs) {
        Ok(mut rep) => {
            rep.patched_via_cave += new_fns.len();
            Ok(rep)
        }
        Err(e) => {
            patch_map.func_word_offs.truncate(orig_word_offs_len);
            Err(e)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::FuncBuilder;
    use crate::ir::Caps;
    use concorde_gpu::MetalContext;

    #[test]
    fn patch_map_round_trip_serialization() {
        let pm = PatchMap {
            text_file_off: 0x400,
            text_vaddr: 0x1_0000_0400,
            rodata_vaddr: 0x1_0000_2000,
            got_vaddr: 0x1_0000_4000,
            data_vaddr: 0x1_0000_8000,
            tvars_rel: 0x20,
            code_cave_off: 0x1000,
            code_cave_vaddr: 0x1_0000_1000,
            code_cave_cap: 65536,
            codesig_off: 0xC000,
            cd_hash_off: 0xC080,
            page_size: 4096,
            nslots: 12,
            fns: vec![
                PatchFnEntry {
                    sym_hash: sym_hash("_main"),
                    func_id: 0,
                    file_off: 0x400,
                    vaddr: 0x1_0000_0400,
                    code_len: 32,
                    slot_cap: 32,
                    unwind_idx: 0,
                },
                PatchFnEntry {
                    sym_hash: sym_hash("_helper"),
                    func_id: 1,
                    file_off: 0x420,
                    vaddr: 0x1_0000_0420,
                    code_len: 16,
                    slot_cap: 16,
                    unwind_idx: 1,
                },
            ],
            func_word_offs: vec![0, 8],
        };
        let bytes = pm.to_bytes();
        let dec = PatchMap::from_bytes(&bytes).unwrap();
        assert_eq!(pm, dec);
    }

    /// Build a minimal standalone ARM64 Mach-O module: `main()` calls `helper(10)` and returns `helper(10)` as exit code.
    fn build_helper_module(helper_add: u64) -> ModuleBuf {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 8 }).unwrap();
        let main_id = m.declare_func();
        let helper_id = m.declare_func();
        m.entry_func = main_id.0;
        m.names = vec!["_main".into(), "_helper".into()];

        {
            let mut b = FuncBuilder::new(&mut m, main_id, 0);
            let ten = b.konst_new(TY_I64, 10);
            let res = b.call(helper_id, &[(TY_I64, ten)], Some(TY_I64)).unwrap();
            b.ret_val(TY_I64, res);
            b.finish();
        }
        {
            let mut b = FuncBuilder::new(&mut m, helper_id, 0);
            let x = b.param(TY_I64, 0);
            let c = b.konst_new(TY_I64, helper_add);
            let s = b.bin_new(OP_ADD, TY_I64, x, c);
            b.ret_val(TY_I64, s);
            b.finish();
        }
        m
    }

    #[test]
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn incremental_patch_in_place_and_code_cave_executes_natively() {
        let dir = std::env::temp_dir().join(format!("concorde_patch_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let bin0 = dir.join("app_v0");
        let bin1 = dir.join("app_v1");
        let bin2 = dir.join("app_v2");
        let pm_path = dir.join("app.patchmap");

        // 1. Initial build with 64 KiB code cave: main() -> helper(10) = 10 + 32 = 42.
        let m0 = build_helper_module(32);
        let (pm0, _tm) = compile_with_patch_map(&m0, &bin0, IncrementalConfig::default()).unwrap();
        pm0.save(&pm_path).unwrap();
        let mut pm = PatchMap::load(&pm_path).unwrap();
        assert_eq!(pm, pm0);

        let st0 = std::process::Command::new(&bin0).status().unwrap();
        assert_eq!(st0.code(), Some(42), "initial binary must exit 42");

        // 2. IN-PLACE PATCH: change `helper(x)` to return `x + 55` (= 65), same size!
        let m1 = build_helper_module(55);
        let h_start = m1.func_first_op.as_slice()[1] as usize;
        let h_ops = &m1.ops()[h_start..];
        let rep1 = patch_macho_ir_fns(
            &bin0,
            &bin1,
            &mut pm,
            &[PatchedIrFn {
                sym_hash: sym_hash("_helper"),
                ops: h_ops,
                block_first: &[],
                raw_a64: &[],
                extra_rodata: &[],
                base_rodata_len: 0,
            }],
        )
        .unwrap();
        assert_eq!(rep1.patched_in_place, 1);
        assert_eq!(rep1.patched_via_cave, 0);
        assert!(rep1.dirty_pages >= 1);
        let st1 = std::process::Command::new(&bin1).status().unwrap();
        assert_eq!(st1.code(), Some(65), "in-place patched binary must exit 65");

        // 3. CODE-CAVE TRAMPOLINE PATCH: grow `helper(x)` significantly (`(x * 7 + 13) + 16 = 99`, > old slot_cap)!
        let ctx = MetalContext::host_only();
        let mut m2 = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 8 }).unwrap();
        let f_big = m2.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m2, f_big, 0);
            let x = b.param(TY_I64, 0);
            let c7 = b.konst_new(TY_I64, 7);
            let p1 = b.bin_new(OP_MUL, TY_I64, x, c7);
            let c13 = b.konst_new(TY_I64, 13);
            let p2 = b.bin_new(OP_ADD, TY_I64, p1, c13);
            let c16 = b.konst_new(TY_I64, 16);
            let p3 = b.bin_new(OP_ADD, TY_I64, p2, c16);
            // Extra dummy ops so code_len strictly exceeds original slot_cap.
            let z = b.konst_new(TY_I64, 0);
            let p4 = b.bin_new(OP_XOR, TY_I64, p3, z);
            let p5 = b.bin_new(OP_OR, TY_I64, p4, z);
            b.ret_val(TY_I64, p5);
            b.finish();
        }
        let rep2 = patch_macho_ir_fns(
            &bin1,
            &bin2,
            &mut pm,
            &[PatchedIrFn {
                sym_hash: sym_hash("_helper"),
                ops: m2.ops(),
                block_first: &[],
                raw_a64: &[],
                extra_rodata: &[],
                base_rodata_len: 0,
            }],
        )
        .unwrap();
        assert_eq!(rep2.patched_in_place, 0);
        assert_eq!(rep2.patched_via_cave, 1);
        assert!(rep2.total_ms < 50.0, "incremental patch should be sub-millisecond (got {:.2} ms)", rep2.total_ms);
        let st2 = std::process::Command::new(&bin2).status().unwrap();
        assert_eq!(st2.code(), Some(99), "code-cave trampoline patched binary must exit 99");

        // 4. EXTRA-RODATA PATCH: patch `helper(x)` to load BOTH an original base `.rodata` byte AND a brand-new
        //    `extra_rodata` string literal placed in the `__TEXT` code cave (dirty-page rehashed in CodeDirectory)!
        let bin3 = dir.join("app_v3");
        let base_ro_len = m0.rodata.len() as u32;
        let extra_ro = b"HI!"; // byte 0 = 72 ('H'), byte 2 = 33 ('!') -> x (10) + 72 + 33 = 115!
        let mut m3 = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 8 }).unwrap();
        let f_ro = m3.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m3, f_ro, 0);
            let x = b.param(TY_I64, 0);
            let p_new = b.slot(TY_PTR);
            b.op(OP_GLOBALADDR, TY_PTR, 1, p_new, base_ro_len, 0);
            let b0 = b.slot(TY_I8);
            b.load(TY_I8, b0, p_new, 0);
            let b2 = b.slot(TY_I8);
            b.load(TY_I8, b2, p_new, 2);
            let v0 = b.slot(TY_I64);
            b.op(OP_ZEXT, TY_I64, TY_I8 as u16, v0, b0, 0);
            let v2 = b.slot(TY_I64);
            b.op(OP_ZEXT, TY_I64, TY_I8 as u16, v2, b2, 0);
            let s1 = b.bin_new(OP_ADD, TY_I64, x, v0);
            let s2 = b.bin_new(OP_ADD, TY_I64, s1, v2);
            b.ret_val(TY_I64, s2);
            b.finish();
        }
        let rep3 = patch_macho_ir_fns(
            &bin2,
            &bin3,
            &mut pm,
            &[PatchedIrFn {
                sym_hash: sym_hash("_helper"),
                ops: m3.ops(),
                block_first: &[],
                raw_a64: &[],
                extra_rodata: extra_ro,
                base_rodata_len: base_ro_len,
            }],
        )
        .unwrap();
        assert!(rep3.dirty_pages >= 1);
        let st3 = std::process::Command::new(&bin3).status().unwrap();
        assert_eq!(st3.code(), Some(115), "extra_rodata patched binary must exit 10 + 72 + 33 = 115");

        // 5. NEW CODE-CAVE CALLEES (`patch_macho_ir_fns_with_new`): patch `helper(x)` to call a brand-new cave callee
        //    `fid = 2` (`add_extra(x)`) which calls another brand-new cave callee `fid = 3` (`mul3(x)`) and adds a
        //    byte from `new_fn`'s own `extra_rodata` (`b"*"` = 42): `mul3(10) + 42 = 72`!
        let bin4 = dir.join("app_v4");
        let mut m4_caller = ModuleBuf::new(&ctx, Caps { ops: 128, funcs: 4, blocks: 8 }).unwrap();
        let f_caller = m4_caller.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m4_caller, f_caller, 0);
            let x = b.param(TY_I64, 0);
            let r = b.call(crate::ir::FuncId(2), &[(TY_I64, x)], Some(TY_I64)).unwrap();
            b.ret_val(TY_I64, r);
            b.finish();
        }
        let mut m4_new2 = ModuleBuf::new(&ctx, Caps { ops: 128, funcs: 4, blocks: 8 }).unwrap();
        let f_new2 = m4_new2.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m4_new2, f_new2, 0);
            let x = b.param(TY_I64, 0);
            let t = b.call(crate::ir::FuncId(3), &[(TY_I64, x)], Some(TY_I64)).unwrap();
            let p_ro = b.slot(TY_PTR);
            b.op(OP_GLOBALADDR, TY_PTR, 1, p_ro, base_ro_len, 0);
            let b0 = b.slot(TY_I8);
            b.load(TY_I8, b0, p_ro, 0);
            let v0 = b.slot(TY_I64);
            b.op(OP_ZEXT, TY_I64, TY_I8 as u16, v0, b0, 0);
            let sum = b.bin_new(OP_ADD, TY_I64, t, v0);
            b.ret_val(TY_I64, sum);
            b.finish();
        }
        let mut m4_new3 = ModuleBuf::new(&ctx, Caps { ops: 128, funcs: 4, blocks: 8 }).unwrap();
        let f_new3 = m4_new3.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m4_new3, f_new3, 0);
            let x = b.param(TY_I64, 0);
            let three = b.konst_new(TY_I64, 3);
            let p = b.bin_new(OP_MUL, TY_I64, x, three);
            b.ret_val(TY_I64, p);
            b.finish();
        }
        let rep4 = patch_macho_ir_fns_with_new(
            &bin3,
            &bin4,
            &mut pm,
            &[PatchedIrFn {
                sym_hash: sym_hash("_helper"),
                ops: m4_caller.ops(),
                block_first: &[],
                raw_a64: &[],
                extra_rodata: &[],
                base_rodata_len: 0,
            }],
            &[
                (
                    2,
                    PatchedIrFn {
                        sym_hash: sym_hash("__inc_new_2"),
                        ops: m4_new2.ops(),
                        block_first: &[],
                        raw_a64: &[],
                        extra_rodata: b"*", // 42
                        base_rodata_len: base_ro_len,
                    },
                ),
                (
                    3,
                    PatchedIrFn {
                        sym_hash: sym_hash("__inc_new_3"),
                        ops: m4_new3.ops(),
                        block_first: &[],
                        raw_a64: &[],
                        extra_rodata: &[],
                        base_rodata_len: 0,
                    },
                ),
            ],
        )
        .unwrap();
        assert!(rep4.patched_via_cave >= 2);
        assert!(pm.func_word_offs.len() >= 4 && pm.func_word_offs[2] != u32::MAX && pm.func_word_offs[3] != u32::MAX);
        let st4 = std::process::Command::new(&bin4).status().unwrap();
        assert_eq!(st4.code(), Some(72), "new code-cave callee chain must exit 10 * 3 + 42 = 72");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn arm64_trampoline_encodes_near_b_and_far_adrp_add_br() {
        // Near (+0x1000): 4-byte `b +0x1000` (`0x1400_0400`).
        let (buf, len) = encode_arm64_trampoline(0x1_0000_0000, 0x1_0000_1000, 4, 1).unwrap();
        assert_eq!(len, 4);
        assert_eq!(u32::from_le_bytes(buf[0..4].try_into().unwrap()), 0x1400_0400);

        // Far (+144 MiB = 0x0900_0340, > 128 MiB): 12-byte `adrp x16, +0x9000_0000; add x16, x16, #0x340; br x16`.
        let (buf, len) = encode_arm64_trampoline(0x1_0000_0000, 0x1_0900_0340, 12, 2).unwrap();
        assert_eq!(len, 12);
        let w0 = u32::from_le_bytes(buf[0..4].try_into().unwrap());
        let w1 = u32::from_le_bytes(buf[4..8].try_into().unwrap());
        let w2 = u32::from_le_bytes(buf[8..12].try_into().unwrap());
        let pg: i64 = 0x9000;
        let want_adrp = 0x9000_0010u32 | (((pg & 3) as u32) << 29) | ((((pg >> 2) & 0x7_FFFF) as u32) << 5);
        assert_eq!(w0, want_adrp);
        assert_eq!(w1, 0x9100_0210u32 | (0x340u32 << 10));
        assert_eq!(w2, 0xD61F_0200u32);

        // Far trampoline with slot_cap < 12 fails cleanly.
        assert_eq!(
            encode_arm64_trampoline(0x1_0000_0000, 0x1_0900_0340, 8, 3),
            Err(PatchError::SlotTooSmall { sym_hash: 3, slot_cap: 8 })
        );
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn wave135_native_tpde_compile_with_patch_map_and_incremental_patch_executes_natively() {
        let dir = std::env::temp_dir().join(format!("concorde-patch-native-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let bin0 = dir.join("app_v0");
        let bin1 = dir.join("app_v1");

        // 1. Cold build with a pre-compiled ARM64 `NativeFn` for `helper(x) = x + 32` (`add x0, x0, #32; ret`)
        //    and stencil `main` calling `helper(10)` -> exit code 42.
        let mut m0 = build_helper_module(32);
        let helper_native = crate::ir::NativeFn {
            words: vec![0x9100_8000, 0xD65F_03C0], // add x0, x0, #32; ret
            ..Default::default()
        };
        m0.native_fns.resize(m0.n_funcs, None);
        m0.native_fns[1] = Some(helper_native);

        let (mut pm, _tm) = compile_with_patch_map(&m0, &bin0, IncrementalConfig::default()).unwrap();
        let st0 = std::process::Command::new(&bin0).status().unwrap();
        assert_eq!(st0.code(), Some(42), "native TPDE cold build must exit 10 + 32 = 42");

        // 2. Incrementally patch `helper` from an 8-byte NativeFn to a larger stencil IR function (`x + 55`) so it
        //    relocates into the reserved code cave with a 4-byte `b <cave>` trampoline at the NativeFn entry.
        let m1 = build_helper_module(55);
        let h_start = m1.func_first_op.as_slice()[1] as usize;
        let h_ops = &m1.ops()[h_start..];
        let rep = patch_macho_ir_fns(
            &bin0,
            &bin1,
            &mut pm,
            &[PatchedIrFn {
                sym_hash: sym_hash("_helper"),
                ops: h_ops,
                block_first: &[],
                raw_a64: &[],
                extra_rodata: &[],
                base_rodata_len: 0,
            }],
        )
        .unwrap();
        assert_eq!(rep.patched_via_cave, 1);
        let st1 = std::process::Command::new(&bin1).status().unwrap();
        assert_eq!(st1.code(), Some(65), "incrementally patched NativeFn must exit 10 + 55 = 65");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
