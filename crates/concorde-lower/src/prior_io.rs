//! Fast zero-dependency binary persistence for `(Prior, ModuleBuf)` (`PriorPack`).
//!
//! Enables precompiled `std` / dependency `.cpack` frontiers and incremental compilation sessions to reload
//! pre-lowered IR modules and canonical `Prior` tables in milliseconds without re-lowering unchanged functions.
//!
//! Wire format (`CCPR\x00\x07\x00\x00`):
//! - 8-byte magic header (`HEADER_LEN = 8`)
//! - `[8..dirty_mod_off]`: `Settings` + `Prior` dirty-essential tables (`tcx`, `prefix`, flat `forms`, `fid`, `items`,
//!   `statics`, `init_of`, `val_of`, `n_funcs`, `adts`, `attr_bits`, `sig_consts`)
//! - `[dirty_mod_off..full_tail_off]`: `ModuleBuf` dirty-essential tables (`n_funcs`, `entry_func`, `rodata`,
//!   `rodata_items`, `data`, `relocs`, `tdata`, `imports`, `dylibs`, `import_lib`, `tlvs`, `tdata_relocs`, `tbss_len`,
//!   `personality`, `data_items`, flat `names`)
//! - `[full_tail_off..footer_off]`: full-only cold tail (`Prior` `keys`/`logs`/`lowered`/`stubs`/`what`/`ext_calls` +
//!   `ModuleBuf` `ops`/`func_first_op`/`block_first_op`/`measured`/`exports`/`raw_a64`) — skipped completely without
//!   paging in by `PriorPack::load_for_dirty_patch` via zero-copy `MappedFile` `mmap`!
//! - 24-byte footer (`FOOTER_LEN = 24`): `dirty_mod_off: u64` + `full_tail_off: u64` + trailing 8-byte hardware
//!   CRC32C integrity checksum over all preceding bytes (enabling single-pass streaming save with zero seek/re-read).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use concorde_check::facts::Facts;
use concorde_check::session::{Provider, Session};
use concorde_check::typed::TypedBody;
use concorde_codegen::ir::{Caps, FuncId, LPAD_CATCH, Measured, MeasuredFn, ModuleBuf, Op, Reloc, RelocTarget, Tlv};
use concorde_codegen::opcodes::*;
use concorde_codegen::patch::{PatchedIrFn, sym_hash};
use concorde_gpu::MetalContext;
use concorde_layout::{AdtTable, HeaderCx};
use concorde_load::{MappedFile, TargetSpec};
use concorde_ty::interner::TyView;
use concorde_ty::solve_cpu::{Tcx, World};
use concorde_ty::solve_cpu::tcx::FxMap;

use crate::R;
use crate::canon::Prefix;
use crate::cx::{Cx, DirtyLocs};
use crate::fx::Fx;
use crate::inst::{Env, Key, LibKrate};
use crate::merge::Shift;
use crate::prior::{OnPrior, PKey, Prior, Settings};
use crate::refs::{Ev, Refs};
use crate::shared::Shared;
use crate::worklist::{OptPolicy, Stub, What, class};

const MAGIC: [u8; 8] = *b"CCPR\x00\x07\x00\x00";
const HEADER_LEN: usize = 8;
const FOOTER_LEN: usize = 24; // `dirty_mod_off: u64` + `full_tail_off: u64` + `csum: u64`

/// Binary persistence handle for pre-lowered `(Prior, ModuleBuf)` packs.
pub struct PriorPack;

impl PriorPack {
    /// Serializes `(prior, m)` into a deterministic, checksummed binary buffer with dirty-essential prefix first and
    /// full-only `ops`/`block_first_op`/`logs`/`measured` tail last so `load_for_dirty_patch` skips the ~280 MB tail.
    pub fn to_bytes(prior: &Prior, m: &ModuleBuf) -> Vec<u8> {
        let est = 4096
            + m.n_ops * 16
            + (m.n_funcs + m.n_blocks) * 4
            + m.rodata.len()
            + m.data.len()
            + m.tdata.len()
            + prior.tcx.n_ents() * 16
            + prior.tcx.pool_len() * 4;
        let mut w = Writer::vec(est);
        w.bytes(&MAGIC);
        write_settings(&mut w, &prior.settings);
        write_prior_dirty(&mut w, prior);
        let dirty_mod_off = w.pos();
        write_module_dirty(&mut w, m);
        let full_tail_off = w.pos();
        write_prior_tail(&mut w, prior);
        write_module_tail(&mut w, m);
        w.u64(dirty_mod_off);
        w.u64(full_tail_off);
        let mut buf = w.into_vec();
        let csum = pack_csum(&buf);
        buf.extend_from_slice(&csum.to_le_bytes());
        buf
    }

    /// Deserializes `(Prior, ModuleBuf)` from `bytes`, allocating `ModuleBuf` buffers on `ctx` (or CPU host-only).
    pub fn from_bytes(bytes: &[u8], ctx: Option<&MetalContext>) -> R<(Prior, ModuleBuf)> {
        Self::from_bytes_with_caps(bytes, ctx, Caps { ops: 0, funcs: 0, blocks: 0 })
    }

    /// Deserializes `(Prior, ModuleBuf)` with additional capacity headroom (`extra_caps`) so subsequent lowering can
    /// append directly into the loaded `ModuleBuf` without reallocating.
    pub fn from_bytes_with_caps(bytes: &[u8], ctx: Option<&MetalContext>, extra_caps: Caps) -> R<(Prior, ModuleBuf)> {
        if bytes.len() < HEADER_LEN + FOOTER_LEN {
            return Err("PriorPack: truncated buffer".into());
        }
        if bytes[..8] != MAGIC {
            return Err("PriorPack: invalid magic or unsupported version".into());
        }
        let csum_off = bytes.len() - 8;
        let footer_off = bytes.len() - FOOTER_LEN;
        let expect_csum = u64::from_le_bytes(bytes[csum_off..].try_into().unwrap());
        let actual_csum = pack_csum(&bytes[..csum_off]);
        if expect_csum != actual_csum {
            return Err(format!("PriorPack: checksum mismatch (expected {expect_csum:#018x}, got {actual_csum:#018x})"));
        }
        let dirty_mod_off = u64::from_le_bytes(bytes[footer_off..footer_off + 8].try_into().unwrap()) as usize;
        let full_tail_off = u64::from_le_bytes(bytes[footer_off + 8..csum_off].try_into().unwrap()) as usize;
        if dirty_mod_off < HEADER_LEN || full_tail_off < dirty_mod_off || full_tail_off > footer_off {
            return Err("PriorPack: corrupt section offsets".into());
        }

        let mut rp = Reader { data: &bytes[HEADER_LEN..dirty_mod_off], pos: 0 };
        let settings = read_settings(&mut rp)?;
        let mut prior = read_prior_dirty(&mut rp, settings)?;
        if rp.pos != rp.data.len() {
            return Err(format!("PriorPack: {} unread bytes in prior dirty section", rp.data.len() - rp.pos));
        }

        let mut rm = Reader { data: &bytes[dirty_mod_off..full_tail_off], pos: 0 };
        let dirty_mod = read_module_dirty(&mut rm)?;
        if rm.pos != rm.data.len() {
            return Err(format!("PriorPack: {} unread bytes in module dirty section", rm.data.len() - rm.pos));
        }

        let mut rt = Reader { data: &bytes[full_tail_off..footer_off], pos: 0 };
        read_prior_tail(&mut rt, &mut prior)?;
        let m = read_module_tail(&mut rt, dirty_mod, ctx, extra_caps)?;
        if rt.pos != rt.data.len() {
            return Err(format!("PriorPack: {} trailing unread bytes", rt.data.len() - rt.pos));
        }
        Ok((prior, m))
    }

    /// Zero-copy `mmap` fast-path loader strictly for [`lower_dirty_fns_pack_only`]: skips full-file checksum and
    /// skips the entire `[full_tail_off..footer_off]` section (`ops`, `block_first_op`, `logs`, `measured`, `stubs`,
    /// `what`), decoding the `Prior` and `ModuleBuf` dirty-essential metadata sections in parallel on 2 threads.
    pub fn load_for_dirty_patch(path: &Path) -> R<(Prior, ModuleBuf)> {
        let map = MappedFile::open(path).map_err(|e| format!("PriorPack::load_for_dirty_patch {}: {e}", path.display()))?;
        Self::from_bytes_for_dirty_patch(map.as_slice())
    }

    /// Slice counterpart of [`Self::load_for_dirty_patch`]: decodes ONLY `[8..full_tail_off]` in parallel without
    /// touching `[full_tail_off..footer_off]` (returning a host-only `ModuleBuf` with `n_ops == 0`, `n_blocks == 0`).
    pub fn from_bytes_for_dirty_patch(bytes: &[u8]) -> R<(Prior, ModuleBuf)> {
        if bytes.len() < HEADER_LEN + FOOTER_LEN {
            return Err("PriorPack: truncated buffer".into());
        }
        if bytes[..8] != MAGIC {
            return Err("PriorPack: invalid magic or unsupported version".into());
        }
        let csum_off = bytes.len() - 8;
        let footer_off = bytes.len() - FOOTER_LEN;
        let dirty_mod_off = u64::from_le_bytes(bytes[footer_off..footer_off + 8].try_into().unwrap()) as usize;
        let full_tail_off = u64::from_le_bytes(bytes[footer_off + 8..csum_off].try_into().unwrap()) as usize;
        if dirty_mod_off < HEADER_LEN || full_tail_off < dirty_mod_off || full_tail_off > footer_off {
            return Err("PriorPack: corrupt section offsets".into());
        }

        let prior_slice = &bytes[HEADER_LEN..dirty_mod_off];
        let mod_slice = &bytes[dirty_mod_off..full_tail_off];
        let (prior_res, mod_res) = std::thread::scope(|s| {
            let hm = s.spawn(|| -> R<DirtyModData> {
                let mut rm = Reader { data: mod_slice, pos: 0 };
                let dm = read_module_dirty(&mut rm)?;
                if rm.pos != rm.data.len() {
                    return Err(format!("PriorPack: {} unread bytes in module dirty section", rm.data.len() - rm.pos));
                }
                Ok(dm)
            });
            let pr = (|| -> R<Prior> {
                let mut rp = Reader { data: prior_slice, pos: 0 };
                let settings = read_settings(&mut rp)?;
                let p = read_prior_dirty(&mut rp, settings)?;
                if rp.pos != rp.data.len() {
                    return Err(format!("PriorPack: {} unread bytes in prior dirty section", rp.data.len() - rp.pos));
                }
                Ok(p)
            })();
            let mr = hm.join().unwrap_or_else(|_| Err("PriorPack: dirty module decode panicked".into()));
            (pr, mr)
        });

        let prior = prior_res?;
        let dm = mod_res?;
        let host_ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&host_ctx, Caps { ops: 16, funcs: 16, blocks: 16 })?;
        apply_dirty_mod_data(&mut m, dm);
        Ok((prior, m))
    }

    /// Atomically saves `(prior, m)` to `path` in one single streaming pass (1 MiB `BufWriter` + in-flight hardware
    /// CRC32C checksum, zero `seek(0)` / re-read, and zero multi-hundred-MiB heap buffer), then atomically renames.
    pub fn save(path: &Path, prior: &Prior, m: &ModuleBuf) -> R<()> {
        use std::io::Write;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| format!("PriorPack::save mkdir {}: {e}", parent.display()))?;
        }
        let tmp = path.with_extension(format!("cpack.tmp.{}", std::process::id()));
        let res = (|| -> std::io::Result<()> {
            let f = std::fs::File::create(&tmp)?;
            let mut w = Writer::file(f);
            w.bytes(&MAGIC);
            write_settings(&mut w, &prior.settings);
            write_prior_dirty(&mut w, prior);
            let dirty_mod_off = w.pos();
            write_module_dirty(&mut w, m);
            let full_tail_off = w.pos();
            write_prior_tail(&mut w, prior);
            write_module_tail(&mut w, m);
            w.u64(dirty_mod_off);
            w.u64(full_tail_off);
            let mut hf = w.into_hashing_file()?;
            let csum = finish_csum(hf.crc, hf.len);
            hf.f.write_all(&csum.to_le_bytes())?;
            hf.f.flush()?;
            Ok(())
        })();
        if let Err(e) = res {
            let _ = std::fs::remove_file(&tmp);
            return Err(format!("PriorPack::save write {}: {e}", tmp.display()));
        }
        std::fs::rename(&tmp, path).map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            format!("PriorPack::save rename {} -> {}: {e}", tmp.display(), path.display())
        })
    }

    /// Loads `(Prior, ModuleBuf)` from `path` via zero-copy `mmap` (full checksum verified).
    pub fn load(path: &Path, ctx: Option<&MetalContext>) -> R<(Prior, ModuleBuf)> {
        Self::load_with_caps(path, ctx, Caps { ops: 0, funcs: 0, blocks: 0 })
    }

    /// Loads `(Prior, ModuleBuf)` from `path` via zero-copy `mmap` with extra IR/func/block headroom.
    pub fn load_with_caps(path: &Path, ctx: Option<&MetalContext>, extra_caps: Caps) -> R<(Prior, ModuleBuf)> {
        let map = MappedFile::open(path).map_err(|e| format!("PriorPack::load {}: {e}", path.display()))?;
        Self::from_bytes_with_caps(map.as_slice(), ctx, extra_caps)
    }

    /// Reads only the leading magic + `Settings` header from `path` without loading the IR payload.
    pub fn peek_settings(path: &Path) -> R<Settings> {
        use std::io::Read;
        let mut f = std::fs::File::open(path).map_err(|e| format!("PriorPack::peek_settings {}: {e}", path.display()))?;
        let mut hdr = [0u8; 256];
        let n = f.read(&mut hdr).map_err(|e| format!("PriorPack::peek_settings read {}: {e}", path.display()))?;
        if n < HEADER_LEN {
            return Err("PriorPack: truncated header".into());
        }
        if hdr[..8] != MAGIC {
            return Err("PriorPack: invalid magic or unsupported version".into());
        }
        let mut r = Reader { data: &hdr[HEADER_LEN..n], pos: 0 };
        read_settings(&mut r)
    }
}

const CRC32C_TABLE: [u32; 256] = {
    let mut t = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 { (c >> 1) ^ 0x82F6_3B78 } else { c >> 1 };
            k += 1;
        }
        t[i] = c;
        i += 1;
    }
    t
};

#[inline]
fn crc32c_sw(mut crc: u32, bytes: &[u8]) -> u32 {
    for &b in bytes {
        crc = (crc >> 8) ^ CRC32C_TABLE[((crc ^ b as u32) & 0xFF) as usize];
    }
    crc
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
unsafe fn crc32c_aarch64(mut crc: u32, mut bytes: &[u8]) -> u32 {
    use std::arch::aarch64::{__crc32cb, __crc32cd, __crc32ch, __crc32cw};
    while bytes.len() >= 8 {
        let w = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        crc = __crc32cd(crc, w);
        bytes = &bytes[8..];
    }
    if bytes.len() >= 4 {
        let w = u32::from_le_bytes(bytes[..4].try_into().unwrap());
        crc = __crc32cw(crc, w);
        bytes = &bytes[4..];
    }
    if bytes.len() >= 2 {
        let w = u16::from_le_bytes(bytes[..2].try_into().unwrap());
        crc = __crc32ch(crc, w);
        bytes = &bytes[2..];
    }
    if let Some(&b) = bytes.first() {
        crc = __crc32cb(crc, b);
    }
    crc
}

#[inline]
fn crc32c_update(crc: u32, bytes: &[u8]) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("crc") {
            // SAFETY: runtime-verified AArch64 `crc` feature.
            return unsafe { crc32c_aarch64(crc, bytes) };
        }
    }
    crc32c_sw(crc, bytes)
}

#[inline]
fn finish_csum(crc: u32, len: u64) -> u64 {
    ((!crc) as u64) | (len.wrapping_mul(0x9E37_79B9_7F4A_7C15) & 0xFFFF_FFFF_0000_0000)
}

#[inline]
fn pack_csum(bytes: &[u8]) -> u64 {
    finish_csum(crc32c_update(!0u32, bytes), bytes.len() as u64)
}

/// Sink underneath a 1 MiB `BufWriter` that hashes each flushed chunk in-flight with hardware CRC32C (zero per-word
/// dispatch overhead, zero second-pass `seek`/`read`).
struct HashingFile {
    f: std::fs::File,
    crc: u32,
    len: u64,
}

impl std::io::Write for HashingFile {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.f.write(buf)?;
        self.crc = crc32c_update(self.crc, &buf[..n]);
        self.len += n as u64;
        Ok(n)
    }
    fn write_all(&mut self, buf: &[u8]) -> std::io::Result<()> {
        self.crc = crc32c_update(self.crc, buf);
        self.len += buf.len() as u64;
        self.f.write_all(buf)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.f.flush()
    }
}

enum WriterSink {
    Vec(Vec<u8>),
    File { w: std::io::BufWriter<HashingFile>, pos: u64, err: Option<std::io::Error> },
}

struct Writer {
    sink: WriterSink,
}

impl Writer {
    fn vec(cap: usize) -> Self {
        Self { sink: WriterSink::Vec(Vec::with_capacity(cap)) }
    }
    fn file(f: std::fs::File) -> Self {
        let hf = HashingFile { f, crc: !0u32, len: 0 };
        Self { sink: WriterSink::File { w: std::io::BufWriter::with_capacity(1 << 20, hf), pos: 0, err: None } }
    }
    #[inline]
    fn pos(&self) -> u64 {
        match &self.sink {
            WriterSink::Vec(v) => v.len() as u64,
            WriterSink::File { pos, .. } => *pos,
        }
    }
    #[inline]
    fn reserve(&mut self, extra: usize) {
        if let WriterSink::Vec(v) = &mut self.sink {
            v.reserve(extra);
        }
    }
    fn into_vec(self) -> Vec<u8> {
        match self.sink {
            WriterSink::Vec(v) => v,
            WriterSink::File { .. } => unreachable!(),
        }
    }
    fn into_hashing_file(self) -> std::io::Result<HashingFile> {
        use std::io::Write;
        match self.sink {
            WriterSink::File { mut w, err, .. } => {
                if let Some(e) = err {
                    return Err(e);
                }
                w.flush()?;
                w.into_inner().map_err(|e| e.into_error())
            }
            WriterSink::Vec(_) => unreachable!(),
        }
    }
    #[inline]
    fn bytes(&mut self, b: &[u8]) {
        use std::io::Write;
        match &mut self.sink {
            WriterSink::Vec(v) => v.extend_from_slice(b),
            WriterSink::File { w, pos, err } => {
                *pos += b.len() as u64;
                if err.is_none()
                    && let Err(e) = w.write_all(b)
                {
                    *err = Some(e);
                }
            }
        }
    }
    #[inline]
    fn u8(&mut self, v: u8) {
        self.bytes(&[v]);
    }
    #[inline]
    fn bool(&mut self, v: bool) {
        self.u8(u8::from(v));
    }
    #[cfg(not(target_endian = "little"))]
    #[inline]
    fn u16(&mut self, v: u16) {
        self.bytes(&v.to_le_bytes());
    }
    #[inline]
    fn u32(&mut self, v: u32) {
        self.bytes(&v.to_le_bytes());
    }
    #[inline]
    fn u64(&mut self, v: u64) {
        self.bytes(&v.to_le_bytes());
    }
    fn opt_u32(&mut self, v: Option<u32>) {
        match v {
            None => self.u8(0),
            Some(x) => {
                self.u8(1);
                self.u32(x);
            }
        }
    }
    fn byte_vec(&mut self, b: &[u8]) {
        self.u32(b.len() as u32);
        self.bytes(b);
    }
    fn str(&mut self, s: &str) {
        self.byte_vec(s.as_bytes());
    }
    fn u32_slice(&mut self, xs: &[u32]) {
        self.u32(xs.len() as u32);
        #[cfg(target_endian = "little")]
        {
            // SAFETY: `u32` has no padding or invalid bit patterns; little-endian matches wire order.
            let raw = unsafe { std::slice::from_raw_parts(xs.as_ptr().cast::<u8>(), std::mem::size_of_val(xs)) };
            self.bytes(raw);
        }
        #[cfg(not(target_endian = "little"))]
        {
            for &x in xs {
                self.u32(x);
            }
        }
    }
    fn u32x4_slice(&mut self, xs: &[[u32; 4]]) {
        self.u32(xs.len() as u32);
        #[cfg(target_endian = "little")]
        {
            // SAFETY: `[u32; 4]` is 16 contiguous bytes with no padding; little-endian matches wire order.
            let raw = unsafe { std::slice::from_raw_parts(xs.as_ptr().cast::<u8>(), std::mem::size_of_val(xs)) };
            self.bytes(raw);
        }
        #[cfg(not(target_endian = "little"))]
        {
            for x in xs {
                for &w in x {
                    self.u32(w);
                }
            }
        }
    }
    fn op_slice(&mut self, xs: &[Op]) {
        self.u32(xs.len() as u32);
        #[cfg(target_endian = "little")]
        {
            // SAFETY: `Op` is `#[repr(C)]` `{ u8, u8, u16, u32, u32, u32 }` (16 bytes, 0 padding bytes).
            const { assert!(std::mem::size_of::<Op>() == 16) };
            let raw = unsafe { std::slice::from_raw_parts(xs.as_ptr().cast::<u8>(), std::mem::size_of_val(xs)) };
            self.bytes(raw);
        }
        #[cfg(not(target_endian = "little"))]
        {
            for op in xs {
                self.u8(op.code);
                self.u8(op.ty);
                self.u16(op.flags);
                self.u32(op.d);
                self.u32(op.a);
                self.u32(op.b);
            }
        }
    }
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> R<&'a [u8]> {
        let end = self.pos.checked_add(n).ok_or("PriorPack: length overflow")?;
        if end > self.data.len() {
            return Err("PriorPack: unexpected EOF".into());
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> R<u8> {
        Ok(self.take(1)?[0])
    }
    fn bool(&mut self) -> R<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            b => Err(format!("PriorPack: invalid bool byte {b}")),
        }
    }
    #[cfg(not(target_endian = "little"))]
    fn u16(&mut self) -> R<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> R<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> R<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn opt_u32(&mut self) -> R<Option<u32>> {
        match self.u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.u32()?)),
            b => Err(format!("PriorPack: invalid Option tag {b}")),
        }
    }
    fn byte_vec(&mut self) -> R<Vec<u8>> {
        let n = self.u32()? as usize;
        Ok(self.take(n)?.to_vec())
    }
    fn string(&mut self) -> R<String> {
        let b = self.byte_vec()?;
        String::from_utf8(b).map_err(|e| format!("PriorPack: invalid UTF-8: {e}"))
    }
    fn u32_vec(&mut self) -> R<Vec<u32>> {
        let n = self.u32()? as usize;
        let bytes = self.take(n.checked_mul(4).ok_or("PriorPack: u32 vec overflow")?)?;
        let mut out = vec![0u32; n];
        #[cfg(target_endian = "little")]
        {
            // SAFETY: destination `out` has `n * 4` writable bytes, little-endian wire format.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.as_mut_ptr().cast::<u8>(), bytes.len());
            }
        }
        #[cfg(not(target_endian = "little"))]
        {
            for (dst, ch) in out.iter_mut().zip(bytes.chunks_exact(4)) {
                *dst = u32::from_le_bytes(ch.try_into().unwrap());
            }
        }
        Ok(out)
    }
    fn u32x4_vec(&mut self) -> R<Vec<[u32; 4]>> {
        let n = self.u32()? as usize;
        let bytes = self.take(n.checked_mul(16).ok_or("PriorPack: [u32; 4] vec overflow")?)?;
        let mut out = vec![[0u32; 4]; n];
        #[cfg(target_endian = "little")]
        {
            // SAFETY: destination `out` has `n * 16` writable bytes, little-endian wire format.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.as_mut_ptr().cast::<u8>(), bytes.len());
            }
        }
        #[cfg(not(target_endian = "little"))]
        {
            for (dst, ch) in out.iter_mut().zip(bytes.chunks_exact(16)) {
                *dst = [
                    u32::from_le_bytes(ch[0..4].try_into().unwrap()),
                    u32::from_le_bytes(ch[4..8].try_into().unwrap()),
                    u32::from_le_bytes(ch[8..12].try_into().unwrap()),
                    u32::from_le_bytes(ch[12..16].try_into().unwrap()),
                ];
            }
        }
        Ok(out)
    }
    fn read_ops_into(&mut self, dst: &mut [Op]) -> R<()> {
        let n = self.u32()? as usize;
        if n != dst.len() {
            return Err(format!("PriorPack: op count mismatch ({n} vs {})", dst.len()));
        }
        let bytes = self.take(n.checked_mul(16).ok_or("PriorPack: op slice overflow")?)?;
        #[cfg(target_endian = "little")]
        {
            const { assert!(std::mem::size_of::<Op>() == 16) };
            // SAFETY: `Op` is 16-byte `#[repr(C)]` POD, destination has `n * 16` writable bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst.as_mut_ptr().cast::<u8>(), bytes.len());
            }
        }
        #[cfg(not(target_endian = "little"))]
        {
            for (op, ch) in dst.iter_mut().zip(bytes.chunks_exact(16)) {
                *op = Op {
                    code: ch[0],
                    ty: ch[1],
                    flags: u16::from_le_bytes(ch[2..4].try_into().unwrap()),
                    d: u32::from_le_bytes(ch[4..8].try_into().unwrap()),
                    a: u32::from_le_bytes(ch[8..12].try_into().unwrap()),
                    b: u32::from_le_bytes(ch[12..16].try_into().unwrap()),
                };
            }
        }
        Ok(())
    }
}

fn write_settings(w: &mut Writer, s: &Settings) {
    w.str(s.target.triple);
    w.opt_u32(s.panic_handler);
    w.opt_u32(s.global_alloc);
    w.bool(s.exports);
    w.bool(s.panic_abort);
    w.bool(s.user_ovf);
    w.u8(s.opt_mode);
}

fn read_settings(r: &mut Reader<'_>) -> R<Settings> {
    let triple = r.string()?;
    let target = TargetSpec::from_triple(&triple)
        .ok_or_else(|| format!("PriorPack: unknown target triple `{triple}`"))?;
    Ok(Settings {
        target,
        panic_handler: r.opt_u32()?,
        global_alloc: r.opt_u32()?,
        exports: r.bool()?,
        panic_abort: r.bool()?,
        user_ovf: r.bool()?,
        opt_mode: r.u8()?,
    })
}

fn write_prior_dirty(w: &mut Writer, p: &Prior) {
    // 1. Frozen `Tcx` interner tables + shared prefix.
    let ents = p.tcx.to_ents_vec();
    let pool = p.tcx.to_pool_vec();
    w.u32x4_slice(&ents);
    w.u32_slice(&pool);
    w.u32(p.prefix.types);
    w.u32(p.prefix.pool);

    // 2. Flat-packed canonical forms (`lens` + contiguous words; `by_hash` is rebuilt on load) + merged `fid`.
    let mut form_lens: Vec<u32> = Vec::with_capacity(p.forms.len());
    let mut total_words: usize = 0;
    for f in &p.forms {
        form_lens.push(f.len() as u32);
        total_words += f.len();
    }
    w.u32_slice(&form_lens);
    w.u32(total_words as u32);
    w.reserve(total_words * 4);
    for f in &p.forms {
        #[cfg(target_endian = "little")]
        {
            // SAFETY: `u32` has no padding or invalid bit patterns; little-endian matches wire order.
            let raw = unsafe { std::slice::from_raw_parts(f.as_ptr().cast::<u8>(), std::mem::size_of_val(f.as_ref())) };
            w.bytes(raw);
        }
        #[cfg(not(target_endian = "little"))]
        {
            for &x in f.as_ref() {
                w.u32(x);
            }
        }
    }
    w.u32_slice(&p.fid);

    // 3. Monomorphic items `(def, fid)`.
    w.u32(p.items.len() as u32);
    w.reserve(p.items.len() * 8);
    for &(d, f) in &p.items {
        w.u32(d);
        w.u32(f);
    }

    // 4. Static maps (sorted by key for bit-exact determinism).
    write_map_u32_u32(w, &p.statics);
    write_map_u32_u32(w, &p.init_of);
    let mut vals: Vec<(u32, bool)> = p.val_of.iter().map(|(&k, &v)| (k, v)).collect();
    vals.sort_unstable_by_key(|x| x.0);
    w.u32(vals.len() as u32);
    w.reserve(vals.len() * 5);
    for (k, v) in vals {
        w.u32(k);
        w.bool(v);
    }

    // 5. Function count + pack-only dirty lowering tables (`AdtTable` + `Shared::attr_bits`).
    w.u64(p.n_funcs as u64);
    match &p.adts {
        Some(tab) => {
            w.u8(1);
            let tb = tab.to_bytes();
            w.u32(tb.len() as u32);
            w.bytes(&tb);
        }
        None => w.u8(0),
    }
    w.u32_slice(&p.attr_bits);
    if p.sig_consts.is_empty() {
        w.u32(0);
    } else {
        let blob = concorde_check::inc_pack::encode_sig_consts_blob(&p.sig_consts);
        w.u32(blob.len() as u32);
        w.bytes(&blob);
    }
}

fn write_prior_tail(w: &mut Writer, p: &Prior) {
    // 1. Per-function `PKey`.
    w.u32(p.keys.len() as u32);
    for &k in &p.keys {
        match k {
            PKey::None => w.u8(0),
            PKey::Item(d) => {
                w.u8(1);
                w.u32(d);
            }
            PKey::Form(g) => {
                w.u8(2);
                w.u32(g);
            }
        }
    }

    // 2. Shard reference logs + shifts + per-function lowered ranges.
    w.u32(p.logs.len() as u32);
    for (refs, shift) in &p.logs {
        w.u32(refs.log.len() as u32);
        for &ev in &refs.log {
            match ev {
                Ev::Func(x) => {
                    w.u8(0);
                    w.u32(x);
                }
                Ev::Static(x) => {
                    w.u8(1);
                    w.u32(x);
                }
                Ev::Vtable(x) => {
                    w.u8(2);
                    w.u32(x);
                }
            }
        }
        let mut vt: Vec<(u32, &Vec<u32>)> = refs.vt.iter().map(|(&k, v)| (k, v)).collect();
        vt.sort_unstable_by_key(|x| x.0);
        w.u32(vt.len() as u32);
        for (k, fs) in vt {
            w.u32(k);
            w.u32_slice(fs);
        }
        w.u32(shift.base_funcs);
        w.u32_slice(&shift.map);
    }
    w.u32(p.lowered.len() as u32);
    for &l in &p.lowered {
        match l {
            None => w.u8(0),
            Some((a, b, c)) => {
                w.u8(1);
                w.u32(a);
                w.u32(b);
                w.u32(c);
            }
        }
    }

    // 3. Stubs, `What`, per-class counters, zeroed TLS names, ext calls.
    w.u32(p.stubs.len() as u32);
    for s in &p.stubs {
        w.u32(s.class as u32);
        w.str(&s.reason);
        w.bool(s.reachable);
        w.bool(s.user);
        w.str(&s.name);
        w.u32(s.fid);
    }
    w.u32(p.what.len() as u32);
    for wh in &p.what {
        w.u8(wh.kind);
        w.u32(wh.def);
        w.u32(wh.owner);
    }
    for &c in &p.ok {
        w.u64(c as u64);
    }
    for &c in &p.stubbed {
        w.u64(c as u64);
    }
    w.u32(p.tls_zeroed.len() as u32);
    for s in &p.tls_zeroed {
        w.str(s);
    }
    w.u32_slice(&p.ext_calls);
}

fn read_prior_dirty(r: &mut Reader<'_>, settings: Settings) -> R<Prior> {
    let ents = r.u32x4_vec()?;
    let pool = r.u32_vec()?;
    let n_types = ents.len();
    let tcx = Tcx::from_view(TyView { ents: &ents, pool: &pool, n_types }, pool.len());
    let prefix = Prefix { types: r.u32()?, pool: r.u32()? };

    let form_lens = r.u32_vec()?;
    let flat_words = r.u32_vec()?;
    let n_forms = form_lens.len();
    let mut forms: Vec<Arc<[u32]>> = Vec::with_capacity(n_forms);
    let mut by_hash = crate::prior::FormIndex::with_capacity(n_forms);
    let mut off = 0usize;
    for (i, len) in form_lens.into_iter().enumerate() {
        let end = off.checked_add(len as usize).ok_or("PriorPack: form length overflow")?;
        if end > flat_words.len() {
            return Err("PriorPack: corrupt form slice bounds".into());
        }
        let slice = &flat_words[off..end];
        let h = crate::shards::form_hash(slice);
        by_hash.push(h, i as u32);
        forms.push(Arc::from(slice));
        off = end;
    }
    if off != flat_words.len() {
        return Err("PriorPack: trailing words in packed forms".into());
    }
    let fid = r.u32_vec()?;

    let n_items = r.u32()? as usize;
    let items_raw = r.take(n_items.checked_mul(8).ok_or("PriorPack: items overflow")?)?;
    let mut items = Vec::with_capacity(n_items);
    for ch in items_raw.chunks_exact(8) {
        items.push((
            u32::from_le_bytes(ch[0..4].try_into().unwrap()),
            u32::from_le_bytes(ch[4..8].try_into().unwrap()),
        ));
    }

    let statics = read_map_u32_u32(r)?;
    let init_of = read_map_u32_u32(r)?;
    let n_vals = r.u32()? as usize;
    let vals_raw = r.take(n_vals.checked_mul(5).ok_or("PriorPack: val_of overflow")?)?;
    let mut val_of: FxMap<u32, bool> = FxMap::default();
    val_of.reserve(n_vals);
    for ch in vals_raw.chunks_exact(5) {
        let k = u32::from_le_bytes(ch[0..4].try_into().unwrap());
        let v = match ch[4] {
            0 => false,
            1 => true,
            b => return Err(format!("PriorPack: invalid bool byte {b}")),
        };
        val_of.insert(k, v);
    }

    let n_funcs = r.u64()? as usize;
    let adts = match r.u8()? {
        0 => None,
        1 => {
            let n = r.u32()? as usize;
            Some(Arc::new(AdtTable::from_bytes(r.take(n)?)?))
        }
        t => return Err(format!("PriorPack: invalid adts tag {t}")),
    };
    let attr_bits = r.u32_vec()?;
    let n_sc = r.u32()? as usize;
    let sig_consts = if n_sc == 0 {
        Arc::default()
    } else {
        Arc::new(concorde_check::inc_pack::decode_sig_consts_blob(r.take(n_sc)?)?)
    };

    Ok(Prior {
        tcx,
        prefix,
        forms,
        by_hash,
        fid,
        items,
        keys: Vec::new(),
        statics,
        init_of,
        val_of,
        logs: Vec::new(),
        lowered: Vec::new(),
        stubs: Vec::new(),
        what: Vec::new(),
        ok: [0usize; class::N],
        stubbed: [0usize; class::N],
        tls_zeroed: Vec::new(),
        ext_calls: Vec::new(),
        n_funcs,
        settings,
        adts,
        attr_bits,
        sig_consts,
    })
}

fn read_prior_tail(r: &mut Reader<'_>, p: &mut Prior) -> R<()> {
    let n_keys = r.u32()? as usize;
    let mut keys = Vec::with_capacity(n_keys);
    for _ in 0..n_keys {
        keys.push(match r.u8()? {
            0 => PKey::None,
            1 => PKey::Item(r.u32()?),
            2 => PKey::Form(r.u32()?),
            t => return Err(format!("PriorPack: invalid PKey tag {t}")),
        });
    }
    p.keys = keys;

    let n_logs = r.u32()? as usize;
    let mut logs = Vec::with_capacity(n_logs);
    for _ in 0..n_logs {
        let n_ev = r.u32()? as usize;
        let mut log = Vec::with_capacity(n_ev);
        for _ in 0..n_ev {
            log.push(match r.u8()? {
                0 => Ev::Func(r.u32()?),
                1 => Ev::Static(r.u32()?),
                2 => Ev::Vtable(r.u32()?),
                t => return Err(format!("PriorPack: invalid Ev tag {t}")),
            });
        }
        let n_vt = r.u32()? as usize;
        let mut vt: FxMap<u32, Vec<u32>> = FxMap::default();
        vt.reserve(n_vt);
        for _ in 0..n_vt {
            vt.insert(r.u32()?, r.u32_vec()?);
        }
        let base_funcs = r.u32()?;
        let map = r.u32_vec()?;
        logs.push((Refs::from_parts(log, vt), Shift { base_funcs, map }));
    }
    p.logs = logs;

    let n_low = r.u32()? as usize;
    let mut lowered = Vec::with_capacity(n_low);
    for _ in 0..n_low {
        lowered.push(match r.u8()? {
            0 => None,
            1 => Some((r.u32()?, r.u32()?, r.u32()?)),
            t => return Err(format!("PriorPack: invalid lowered tag {t}")),
        });
    }
    p.lowered = lowered;

    let n_stubs = r.u32()? as usize;
    let mut stubs = Vec::with_capacity(n_stubs);
    for _ in 0..n_stubs {
        stubs.push(Stub {
            class: r.u32()? as usize,
            reason: r.string()?,
            reachable: r.bool()?,
            user: r.bool()?,
            name: r.string()?,
            fid: r.u32()?,
        });
    }
    p.stubs = stubs;

    let n_what = r.u32()? as usize;
    let mut what = Vec::with_capacity(n_what);
    for _ in 0..n_what {
        what.push(What { kind: r.u8()?, def: r.u32()?, owner: r.u32()? });
    }
    p.what = what;

    for slot in &mut p.ok {
        *slot = r.u64()? as usize;
    }
    for slot in &mut p.stubbed {
        *slot = r.u64()? as usize;
    }
    let n_tls = r.u32()? as usize;
    let mut tls_zeroed = Vec::with_capacity(n_tls);
    for _ in 0..n_tls {
        tls_zeroed.push(r.string()?);
    }
    p.tls_zeroed = tls_zeroed;
    p.ext_calls = r.u32_vec()?;
    Ok(())
}

fn write_map_u32_u32(w: &mut Writer, map: &FxMap<u32, u32>) {
    let mut pairs: Vec<(u32, u32)> = map.iter().map(|(&k, &v)| (k, v)).collect();
    pairs.sort_unstable_by_key(|x| x.0);
    w.u32(pairs.len() as u32);
    w.reserve(pairs.len() * 8);
    for (k, v) in pairs {
        w.u32(k);
        w.u32(v);
    }
}

fn read_map_u32_u32(r: &mut Reader<'_>) -> R<FxMap<u32, u32>> {
    let n = r.u32()? as usize;
    let raw = r.take(n.checked_mul(8).ok_or("PriorPack: map overflow")?)?;
    let mut out: FxMap<u32, u32> = FxMap::default();
    out.reserve(n);
    for ch in raw.chunks_exact(8) {
        out.insert(
            u32::from_le_bytes(ch[0..4].try_into().unwrap()),
            u32::from_le_bytes(ch[4..8].try_into().unwrap()),
        );
    }
    Ok(out)
}

fn write_relocs(w: &mut Writer, relocs: &[Reloc]) {
    w.u32(relocs.len() as u32);
    w.reserve(relocs.len() * 13);
    for rel in relocs {
        w.u32(rel.at);
        match rel.target {
            RelocTarget::Func(f) => {
                w.u8(0);
                w.u32(f.0);
            }
            RelocTarget::Rodata(o) => {
                w.u8(1);
                w.u32(o);
            }
            RelocTarget::Data(o) => {
                w.u8(2);
                w.u32(o);
            }
        }
        w.u32(rel.addend);
    }
}

fn read_relocs(r: &mut Reader<'_>) -> R<Vec<Reloc>> {
    let n = r.u32()? as usize;
    let raw = r.take(n.checked_mul(13).ok_or("PriorPack: relocs overflow")?)?;
    let mut out = Vec::with_capacity(n);
    for ch in raw.chunks_exact(13) {
        let at = u32::from_le_bytes(ch[0..4].try_into().unwrap());
        let val = u32::from_le_bytes(ch[5..9].try_into().unwrap());
        let target = match ch[4] {
            0 => RelocTarget::Func(FuncId(val)),
            1 => RelocTarget::Rodata(val),
            2 => RelocTarget::Data(val),
            t => return Err(format!("PriorPack: invalid RelocTarget tag {t}")),
        };
        let addend = u32::from_le_bytes(ch[9..13].try_into().unwrap());
        out.push(Reloc { at, target, addend });
    }
    Ok(out)
}

/// Plain `Send` bundle of `ModuleBuf` dirty-essential fields so `load_for_dirty_patch` can decode them on a worker
/// thread in parallel with `read_prior_dirty` without touching Metal buffers.
struct DirtyModData {
    n_funcs: usize,
    entry_func: u32,
    rodata: Vec<u8>,
    data: Vec<u8>,
    tdata: Vec<u8>,
    imports: Vec<String>,
    weak_imports: Vec<String>,
    dylibs: Vec<String>,
    import_lib: std::collections::HashMap<String, u8>,
    relocs: Vec<Reloc>,
    tlvs: Vec<Tlv>,
    tdata_relocs: Vec<Reloc>,
    tbss_len: u32,
    personality: Option<(FuncId, u32)>,
    data_items: Vec<(u32, u32)>,
    rodata_items: Vec<(u32, u32, u8)>,
    names: Vec<Box<str>>,
}

fn apply_dirty_mod_data(m: &mut ModuleBuf, dm: DirtyModData) {
    m.n_funcs = dm.n_funcs;
    m.entry_func = dm.entry_func;
    m.rodata = dm.rodata;
    m.data = dm.data;
    m.tdata = dm.tdata;
    m.imports = dm.imports;
    m.weak_imports = dm.weak_imports;
    m.dylibs = dm.dylibs;
    m.import_lib = dm.import_lib;
    m.relocs = dm.relocs;
    m.tlvs = dm.tlvs;
    m.tdata_relocs = dm.tdata_relocs;
    m.tbss_len = dm.tbss_len;
    m.personality = dm.personality;
    m.data_items = dm.data_items;
    m.rodata_items = dm.rodata_items;
    m.names = dm.names;
}

fn write_module_dirty(w: &mut Writer, m: &ModuleBuf) {
    w.u32(m.n_funcs as u32);
    w.u32(m.entry_func);
    w.byte_vec(&m.rodata);
    w.byte_vec(&m.data);
    w.byte_vec(&m.tdata);

    w.u32(m.imports.len() as u32);
    for s in &m.imports {
        w.str(s);
    }
    w.u32(m.weak_imports.len() as u32);
    for s in &m.weak_imports {
        w.str(s);
    }
    w.u32(m.dylibs.len() as u32);
    for s in &m.dylibs {
        w.str(s);
    }
    let mut ilib: Vec<(&String, u8)> = m.import_lib.iter().map(|(k, &v)| (k, v)).collect();
    ilib.sort_unstable_by(|a, b| a.0.cmp(b.0));
    w.u32(ilib.len() as u32);
    for (k, v) in ilib {
        w.str(k);
        w.u8(v);
    }

    write_relocs(w, &m.relocs);
    w.u32(m.tlvs.len() as u32);
    w.reserve(m.tlvs.len() * 5);
    for t in &m.tlvs {
        w.bool(t.zero);
        w.u32(t.off);
    }
    write_relocs(w, &m.tdata_relocs);
    w.u32(m.tbss_len);

    match m.personality {
        None => w.u8(0),
        Some((f, off)) => {
            w.u8(1);
            w.u32(f.0);
            w.u32(off);
        }
    }
    w.u32(m.data_items.len() as u32);
    w.reserve(m.data_items.len() * 8);
    for &(o, l) in &m.data_items {
        w.u32(o);
        w.u32(l);
    }
    w.u32(m.rodata_items.len() as u32);
    w.reserve(m.rodata_items.len() * 9);
    for &(o, l, a) in &m.rodata_items {
        w.u32(o);
        w.u32(l);
        w.u8(a);
    }

    // Flat-packed `names`: length table + contiguous UTF-8 blob (single UTF-8 validation on read).
    let mut name_lens: Vec<u32> = Vec::with_capacity(m.names.len());
    let mut total_bytes: usize = 0;
    for s in &m.names {
        name_lens.push(s.len() as u32);
        total_bytes += s.len();
    }
    w.u32_slice(&name_lens);
    w.u32(total_bytes as u32);
    w.reserve(total_bytes);
    for s in &m.names {
        w.bytes(s.as_bytes());
    }
}

fn read_module_dirty(r: &mut Reader<'_>) -> R<DirtyModData> {
    let n_funcs = r.u32()? as usize;
    let entry_func = r.u32()?;
    let rodata = r.byte_vec()?;
    let data = r.byte_vec()?;
    let tdata = r.byte_vec()?;

    let n_imp = r.u32()? as usize;
    let imports = (0..n_imp).map(|_| r.string()).collect::<R<_>>()?;
    let n_weak = r.u32()? as usize;
    let weak_imports = (0..n_weak).map(|_| r.string()).collect::<R<_>>()?;
    let n_dy = r.u32()? as usize;
    let dylibs = (0..n_dy).map(|_| r.string()).collect::<R<_>>()?;
    let n_ilib = r.u32()? as usize;
    let mut import_lib = std::collections::HashMap::with_capacity(n_ilib);
    for _ in 0..n_ilib {
        import_lib.insert(r.string()?, r.u8()?);
    }

    let relocs = read_relocs(r)?;
    let n_tlvs = r.u32()? as usize;
    let tlvs_raw = r.take(n_tlvs.checked_mul(5).ok_or("PriorPack: tlvs overflow")?)?;
    let mut tlvs = Vec::with_capacity(n_tlvs);
    for ch in tlvs_raw.chunks_exact(5) {
        let zero = match ch[0] {
            0 => false,
            1 => true,
            b => return Err(format!("PriorPack: invalid bool byte {b}")),
        };
        let off = u32::from_le_bytes(ch[1..5].try_into().unwrap());
        tlvs.push(Tlv { zero, off });
    }
    let tdata_relocs = read_relocs(r)?;
    let tbss_len = r.u32()?;

    let personality = match r.u8()? {
        0 => None,
        1 => Some((FuncId(r.u32()?), r.u32()?)),
        t => return Err(format!("PriorPack: invalid personality tag {t}")),
    };
    let n_di = r.u32()? as usize;
    let di_raw = r.take(n_di.checked_mul(8).ok_or("PriorPack: data_items overflow")?)?;
    let mut data_items = Vec::with_capacity(n_di);
    for ch in di_raw.chunks_exact(8) {
        data_items.push((
            u32::from_le_bytes(ch[0..4].try_into().unwrap()),
            u32::from_le_bytes(ch[4..8].try_into().unwrap()),
        ));
    }
    let n_ri = r.u32()? as usize;
    let ri_raw = r.take(n_ri.checked_mul(9).ok_or("PriorPack: rodata_items overflow")?)?;
    let mut rodata_items = Vec::with_capacity(n_ri);
    for ch in ri_raw.chunks_exact(9) {
        rodata_items.push((
            u32::from_le_bytes(ch[0..4].try_into().unwrap()),
            u32::from_le_bytes(ch[4..8].try_into().unwrap()),
            ch[8],
        ));
    }

    let name_lens = r.u32_vec()?;
    let total_bytes = r.u32()? as usize;
    let raw_utf8 = r.take(total_bytes)?;
    let all_str = std::str::from_utf8(raw_utf8).map_err(|e| format!("PriorPack: invalid names UTF-8: {e}"))?;
    let mut names: Vec<Box<str>> = Vec::with_capacity(name_lens.len());
    let mut off = 0usize;
    for len in name_lens {
        let end = off.checked_add(len as usize).ok_or("PriorPack: name length overflow")?;
        let s = all_str.get(off..end).ok_or("PriorPack: corrupt name slice bounds")?;
        names.push(Box::<str>::from(s));
        off = end;
    }
    if off != all_str.len() {
        return Err("PriorPack: trailing bytes in packed names".into());
    }

    Ok(DirtyModData {
        n_funcs,
        entry_func,
        rodata,
        data,
        tdata,
        imports,
        weak_imports,
        dylibs,
        import_lib,
        relocs,
        tlvs,
        tdata_relocs,
        tbss_len,
        personality,
        data_items,
        rodata_items,
        names,
    })
}

fn write_module_tail(w: &mut Writer, m: &ModuleBuf) {
    w.u32(m.n_ops as u32);
    w.u32(m.n_blocks as u32);
    w.u64(m.bound_words);
    w.op_slice(&m.ops.as_slice()[..m.n_ops]);
    w.u32_slice(&m.func_first_op.as_slice()[..m.n_funcs]);
    w.u32_slice(&m.block_first_op.as_slice()[..m.n_blocks]);

    match m.measured.as_deref() {
        None => w.u8(0),
        Some(ms) => {
            w.u8(1);
            w.u32(ms.lo);
            w.u32(ms.hi);
            w.u32(ms.funcs.len() as u32);
            for f in &ms.funcs {
                w.u32(f.first);
                w.u32(f.id);
                w.u32(f.words);
                w.bool(f.pads);
                w.u32(f.refs.0);
                w.u32(f.refs.1);
                w.u32(f.refs.2);
            }
            w.u32(ms.refs.len() as u32);
            for piece in &ms.refs {
                w.u32_slice(piece);
            }
        }
    }
    w.u32(m.exports.len() as u32);
    for (s, f) in &m.exports {
        w.str(s);
        w.u32(*f);
    }
    w.u32(m.data_exports.len() as u32);
    for (s, o) in &m.data_exports {
        w.str(s);
        w.u32(*o);
    }
    w.u32(m.init_array.unwrap_or(u32::MAX));
    w.u32(m.link_files.len() as u32);
    for p in &m.link_files {
        w.str(&p.to_string_lossy());
    }
    w.u32(m.vtable_method_relocs.len() as u32);
    for &(o, d) in &m.vtable_method_relocs {
        w.u32(o);
        w.u32(d);
    }
    w.u32(m.virt_called.len() as u32);
    for &b in &m.virt_called {
        w.bool(b);
    }
    w.u32_slice(&m.raw_a64);
    w.bool(m.compact_eh);
}

fn read_module_tail(
    r: &mut Reader<'_>,
    dm: DirtyModData,
    ctx: Option<&MetalContext>,
    extra_caps: Caps,
) -> R<ModuleBuf> {
    let n_ops = r.u32()? as usize;
    let n_blocks = r.u32()? as usize;
    let bound_words = r.u64()?;

    let caps = Caps {
        ops: n_ops.saturating_add(extra_caps.ops).max(16),
        funcs: dm.n_funcs.saturating_add(extra_caps.funcs).max(16),
        blocks: n_blocks.saturating_add(extra_caps.blocks).max(16),
    };
    let host_ctx;
    let mctx = match ctx {
        Some(c) => c,
        None => {
            host_ctx = MetalContext::host_only();
            &host_ctx
        }
    };
    let mut m = ModuleBuf::new(mctx, caps)?;
    apply_dirty_mod_data(&mut m, dm);
    m.n_ops = n_ops;
    m.n_blocks = n_blocks;
    m.bound_words = bound_words;

    r.read_ops_into(&mut m.ops.as_mut_slice()[..n_ops])?;
    let ff = r.u32_vec()?;
    if ff.len() != m.n_funcs {
        return Err("PriorPack: func_first_op count mismatch".into());
    }
    m.func_first_op.as_mut_slice()[..m.n_funcs].copy_from_slice(&ff);
    let bf = r.u32_vec()?;
    if bf.len() != n_blocks {
        return Err("PriorPack: block_first_op count mismatch".into());
    }
    m.block_first_op.as_mut_slice()[..n_blocks].copy_from_slice(&bf);

    m.measured = match r.u8()? {
        0 => None,
        1 => {
            let lo = r.u32()?;
            let hi = r.u32()?;
            let nf = r.u32()? as usize;
            let mut funcs = Vec::with_capacity(nf);
            for _ in 0..nf {
                funcs.push(MeasuredFn {
                    first: r.u32()?,
                    id: r.u32()?,
                    words: r.u32()?,
                    pads: r.bool()?,
                    refs: (r.u32()?, r.u32()?, r.u32()?),
                });
            }
            let nr = r.u32()? as usize;
            let refs = (0..nr).map(|_| r.u32_vec()).collect::<R<_>>()?;
            Some(Box::new(Measured { lo, hi, funcs, refs }))
        }
        t => return Err(format!("PriorPack: invalid measured tag {t}")),
    };
    let n_exp = r.u32()? as usize;
    m.exports = (0..n_exp).map(|_| Ok((r.string()?, r.u32()?))).collect::<R<_>>()?;
    let n_dexp = r.u32()? as usize;
    m.data_exports = (0..n_dexp).map(|_| Ok((r.string()?, r.u32()?))).collect::<R<_>>()?;
    m.init_array = Some(r.u32()?).filter(|&o| o != u32::MAX);
    let n_arch = r.u32()? as usize;
    m.link_files = (0..n_arch).map(|_| r.string().map(PathBuf::from)).collect::<R<_>>()?;
    let n_vmr = r.u32()? as usize;
    m.vtable_method_relocs = (0..n_vmr).map(|_| Ok((r.u32()?, r.u32()?))).collect::<R<_>>()?;
    let n_vc = r.u32()? as usize;
    m.virt_called = (0..n_vc).map(|_| r.bool()).collect::<R<_>>()?;
    m.raw_a64 = r.u32_vec()?;
    m.compact_eh = r.bool()?;

    Ok(m)
}

/// Owned re-lowered IR payload for one dirty function, ready to pass into
/// `concorde_codegen::patch::patch_macho_ir_fns` (via [`Self::as_patched`]) or `JitImage::patch_ir_fn_with_rodata`.
#[derive(Clone, Debug)]
pub struct LoweredDirtyFn {
    pub def: u32,
    pub fid: u32,
    pub symbol: String,
    pub sym_hash: u64,
    pub ops: Vec<Op>,
    /// Local block table: `block_first[b]` is the op index inside `ops` (`0..ops.len()`).
    pub block_first: Vec<u32>,
    /// Optional raw ARM64 instruction words referenced by `OP_RAW_A64`.
    pub raw_a64: Vec<u32>,
    /// Genuinely new read-only bytes appended past `base_rodata_len` (empty when all literals/rodata dedup against
    /// `base_mod.rodata`). Any `OP_GLOBALADDR(sub=1, a >= base_rodata_len)` indexes `extra_rodata[a - base_rodata_len..]`.
    pub extra_rodata: Vec<u8>,
    /// Byte length of `base_mod.rodata`; offsets `< base_rodata_len` stay in the live image's `__const` section.
    pub base_rodata_len: u32,
    /// True when this function is a newly introduced helper/closure callee (`fid >= base_mod.n_funcs`) to be emitted
    /// into the `__TEXT` code cave rather than patching an existing entry in `PatchMap`.
    pub is_new: bool,
}

impl LoweredDirtyFn {
    /// Borrows this function as a [`PatchedIrFn`] for `patch_macho_ir_fns`.
    #[inline]
    pub fn as_patched(&self) -> PatchedIrFn<'_> {
        PatchedIrFn {
            sym_hash: self.sym_hash,
            ops: &self.ops,
            block_first: &self.block_first,
            raw_a64: &self.raw_a64,
            extra_rodata: &self.extra_rodata,
            base_rodata_len: self.base_rodata_len,
        }
    }
}

/// Reconstructs pre-existing `core::panic::Location<'static>` offsets in `base_mod.data` from `base_mod.relocs` +
/// `base_mod.rodata` so `lower_dirty_fns` reuses live `Location` records without growing `data`/`relocs`.
fn reconstruct_dirty_locs(cx: &mut Cx<'_>, base_mod: &ModuleBuf) -> Option<Box<DirtyLocs>> {
    let rt = cx.loc_ref_ty().ok()?;
    let lt = cx.ent(rt)[1];
    let tl = cx.tl(lt).ok()?;
    let concorde_layout::data::FieldsShape::Arbitrary { offsets, .. } = &tl.l.fields else { return None };
    let (fo, lo, co) = (offsets[0] as usize, offsets[1] as usize, offsets[2] as usize);
    let size = tl.size as usize;
    if size < 24 || fo + 16 > size || lo + 4 > size || co + 4 > size {
        return None;
    }
    let mut exact = FxMap::default();
    let mut by_file = FxMap::default();
    let mut any = None;
    for r in &base_mod.relocs {
        let RelocTarget::Rodata(ro_off) = r.target else { continue };
        if r.addend != 0 || (r.at as usize) < fo {
            continue;
        }
        let off = r.at as usize - fo;
        if off % 8 != 0 || off + size > base_mod.data.len() {
            continue;
        }
        let flen = u64::from_le_bytes(base_mod.data[off + fo + 8..off + fo + 16].try_into().ok()?) as usize;
        let ro_lo = ro_off as usize;
        let ro_hi = ro_lo.saturating_add(flen);
        if flen == 0 || flen > 512 || ro_hi >= base_mod.rodata.len() || base_mod.rodata[ro_hi] != 0 {
            continue;
        }
        let Ok(fname) = std::str::from_utf8(&base_mod.rodata[ro_lo..ro_hi]) else { continue };
        let line = u32::from_le_bytes(base_mod.data[off + lo..off + lo + 4].try_into().ok()?);
        let col = u32::from_le_bytes(base_mod.data[off + co..off + co + 4].try_into().ok()?);
        let off32 = off as u32;
        exact.entry((fname.to_string(), line, col)).or_insert(off32);
        by_file.entry(fname.to_string()).or_insert(off32);
        if any.is_none() {
            any = Some(off32);
        }
    }
    any.map(|_| Box::new(DirtyLocs { exact, by_file, any }))
}

/// Renumbers all referenced block IDs in `ops[..]` to dense local IDs `0..block_first.len()` with `0..ops.len()`
/// local op offsets (the exact contract expected by `patch_macho_ir_fns` and `JitImage::patch_ir_fn`).
fn localize_fn_blocks(ops: &mut [Op], global_block_first: &[u32], fn_start: usize) -> R<Vec<u32>> {
    let ops_len = ops.len();
    let mut map: FxMap<u32, u32> = FxMap::default();
    let mut local_first: Vec<u32> = Vec::new();
    let mut intern = |gbid: u32| -> R<u32> {
        if let Some(&l) = map.get(&gbid) {
            return Ok(l);
        }
        let raw = *global_block_first
            .get(gbid as usize)
            .ok_or_else(|| format!("lower_dirty_fns: block {gbid} out of range"))? as usize;
        if raw < fn_start || raw > fn_start + ops_len {
            return Err(format!("lower_dirty_fns: block {gbid} offset {raw} outside [{fn_start}, {})", fn_start + ops_len));
        }
        let lid = local_first.len() as u32;
        local_first.push((raw - fn_start) as u32);
        map.insert(gbid, lid);
        Ok(lid)
    };
    for op in ops.iter_mut().skip(1) {
        match op.code {
            OP_BR => op.a = intern(op.a)?,
            OP_JMPNZ | OP_JMPZ | OP_BR_OVF => op.b = intern(op.b)?,
            OP_JMP_EQ..=OP_JMP_SLE => op.d = intern(op.d)?,
            OP_CALL | OP_CALLIND | OP_CALLEXT if (op.b & !LPAD_CATCH) != 0 => {
                let catch = op.b & LPAD_CATCH;
                let gbid = (op.b & !LPAD_CATCH) - 1;
                let lid = intern(gbid)?;
                op.b = catch | (lid + 1);
            }
            _ => {}
        }
    }
    Ok(local_first)
}

/// Zero-GPU, pack-only environment for [`lower_dirty_fns_pack_only`]: requires ONLY `CheckedPack` (`facts`,
/// `sworld`, `tcx`) + `PriorPack` (`on_prior` with embedded `AdtTable` + `attr_bits`, `base_mod`) — ZERO
/// `FrontSnapshot`, ZERO `Dump`, ZERO `Expander`, ZERO `Corpus`, and ZERO Metal GPU!
pub struct PackDirtyEnv<'a> {
    pub facts: &'a Facts,
    pub sworld: &'a World,
    pub tcx: Tcx,
    pub user_krate: u32,
    pub user_file: String,
    pub target: TargetSpec,
    pub panic_abort: bool,
    pub overflow_checks: bool,
    pub libs: Arc<[LibKrate]>,
}

/// Zero-GPU pack-only variant of [`lower_dirty_fns`]: re-lowers ONLY the `K` dirty monomorphic functions directly
/// from `CheckedPack` + `PriorPack` (`on_prior.prior.adts` + `on_prior.prior.attr_bits`) without loading
/// `FrontSnapshot` or touching Metal GPU (`< 1 ms` per dirty fn).
///
/// Soundness invariant: returns `Err(...)` cleanly for automatic fallback if `on_prior.prior.adts` is absent, if a
/// dirty body requires full `Provider` (`format_args!`, `asm!`, `offset_of!`, unevaluated `ceval`), or if it
/// introduces any brand-new callee/generic/data/tdata/import/tlv/reloc outside `base_mod`.
pub fn lower_dirty_fns_pack_only<'a>(
    env: PackDirtyEnv<'a>,
    mut sess: Session<'a>,
    on_prior: &'a OnPrior,
    base_mod: &ModuleBuf,
    dirty: Vec<(u32, Arc<TypedBody>)>,
    opt_mode: u8,
) -> R<Vec<LoweredDirtyFn>> {
    if dirty.is_empty() {
        return Ok(Vec::new());
    }
    let prior = &on_prior.prior;
    let adts = prior
        .adts
        .as_ref()
        .ok_or("lower_dirty_fns_pack_only: PriorPack has no embedded AdtTable")?;
    // `prior.adts` references type IDs interned during cold lowering into `prior.tcx`.
    // Support both directions cleanly:
    // - `env.tcx` extends `prior.tcx` (e.g. `inc_patch.rs` seeded `pack.tcx = prior.tcx.clone()` before
    //   `recheck_reparsed_body`, appending local types like `[u8; 7]`): use `env.tcx` directly!
    // - `env.tcx` is a matching prefix of `prior.tcx`: use `prior.tcx.clone()` so `prior.adts` IDs stay in bounds!
    let env_ents = env.tcx.to_ents_vec();
    let prior_ents = prior.tcx.to_ents_vec();
    let shared = env_ents.len().min(prior_ents.len());
    if env_ents[..shared] != prior_ents[..shared] {
        return Err("lower_dirty_fns_pack_only: dirty body interned divergent type(s) vs Prior::tcx".into());
    }
    let use_tcx = if env_ents.len() >= prior_ents.len() { env.tcx } else { prior.tcx.clone() };
    let (targets, by_def, closures) = resolve_dirty_targets(on_prior, base_mod, dirty)?;
    sess.fill_shared(by_def, closures);
    if !prior.sig_consts.is_empty() {
        if sess.sig_consts.is_empty() {
            sess.sig_consts = Arc::clone(&prior.sig_consts);
        } else {
            let map = Arc::make_mut(&mut sess.sig_consts);
            for (&k, v) in prior.sig_consts.iter() {
                map.entry(k).or_insert_with(|| Arc::clone(v));
            }
        }
    }

    let hcx = HeaderCx::with_table_no_dump(env.sworld, use_tcx, Arc::clone(adts));
    let sh = Arc::new(Shared::new(env.sworld.defs.len(), 0));
    sh.seed_attr_bits(&prior.attr_bits);
    let mut cx = Cx {
        user_krate: env.user_krate,
        libs: env.libs,
        target: env.target,
        user_file: env.user_file,
        panic_abort: env.panic_abort,
        user_ovf: env.overflow_checks,
        opt_mode,
        prior: Some(on_prior),
        ..Cx::new_pack_only(env.facts, env.sworld, sess, hcx, sh)
    };
    cx.init_krate_table();
    lower_dirty_fns_with_cx(&mut cx, on_prior, base_mod, targets, opt_mode, env.target, true)
}

fn resolve_dirty_targets(
    on_prior: &OnPrior,
    base_mod: &ModuleBuf,
    dirty: Vec<(u32, Arc<TypedBody>)>,
) -> R<(Vec<(u32, u32, String)>, FxMap<u32, Arc<TypedBody>>, FxMap<u32, (u32, u32)>)> {
    let prior = &on_prior.prior;
    let mut targets: Vec<(u32, u32, String)> = Vec::with_capacity(dirty.len());
    let mut by_def: FxMap<u32, Arc<TypedBody>> = FxMap::default();
    let mut closures: FxMap<u32, (u32, u32)> = FxMap::default();
    by_def.reserve(dirty.len());
    for (def, tb) in dirty {
        let fid = on_prior
            .host_def(def)
            .and_then(|h| prior.item(h))
            .ok_or_else(|| format!("lower_dirty_fns: def {def} is not a monomorphic item in Prior"))?;
        let sym = base_mod
            .names
            .get(fid as usize)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| format!("lower_dirty_fns: prior fid {fid} (def {def}) has no symbol in base_mod"))?;
        for c in &tb.closures {
            closures.insert(c.def, (def, c.node));
        }
        targets.push((def, fid, sym.to_string()));
        by_def.insert(def, tb);
    }
    Ok((targets, by_def, closures))
}

/// Incrementally re-lowers ONLY the `K` modified monomorphic functions in `dirty` against a resident `(on_prior,
/// base_mod)` session, applying mid-end + peephole optimization and local block renumbering.
///
/// Soundness invariant: returns `Err(...)` (so callers cleanly fall back to `FromPrefix`/`Full` rebuild) if any
/// edited body is not already in `on_prior`, lacks a symbol in `base_mod`, or introduces a brand-new callee,
/// generic instance, static, import, or TLV not already present in `base_mod`.
pub fn lower_dirty_fns<'a>(
    env: Env<'a>,
    mut sess: Session<'a>,
    prov: Provider<'a>,
    on_prior: &'a OnPrior,
    base_mod: &ModuleBuf,
    dirty: Vec<(u32, Arc<TypedBody>)>,
    opt_mode: u8,
) -> R<Vec<LoweredDirtyFn>> {
    if dirty.is_empty() {
        return Ok(Vec::new());
    }
    let (targets, by_def, closures) = resolve_dirty_targets(on_prior, base_mod, dirty)?;
    sess.fill_shared(by_def, closures);
    if !on_prior.prior.sig_consts.is_empty() {
        if sess.sig_consts.is_empty() {
            sess.sig_consts = Arc::clone(&on_prior.prior.sig_consts);
        } else {
            let map = Arc::make_mut(&mut sess.sig_consts);
            for (&k, v) in on_prior.prior.sig_consts.iter() {
                map.entry(k).or_insert_with(|| Arc::clone(v));
            }
        }
    }

    let hcx = match env.adts {
        Some(t) => HeaderCx::with_adts(env.dump, env.sworld, env.tcx, t),
        None => HeaderCx::with_tcx(env.dump, env.sworld, env.tcx),
    };
    let target = env.target;
    let mut cx = Cx {
        user_krate: env.user_krate,
        libs: env.libs,
        target,
        user_file: env.user_file,
        panic_abort: env.panic_abort,
        user_ovf: env.overflow_checks,
        opt_mode,
        prior: Some(on_prior),
        ..Cx::new(env.facts, env.sworld, sess, prov, hcx)
    };
    cx.init_krate_table();
    lower_dirty_fns_with_cx(&mut cx, on_prior, base_mod, targets, opt_mode, target, false)
}

/// Maximum newly introduced helper/closure callees drained into `__TEXT` code cave during pack-only incremental patch.
const MAX_NEW_DIRTY_CALLEES: usize = 32;

fn lower_dirty_fns_with_cx<'a>(
    cx: &mut Cx<'a>,
    on_prior: &'a OnPrior,
    base_mod: &ModuleBuf,
    targets: Vec<(u32, u32, String)>,
    opt_mode: u8,
    target: TargetSpec,
    allow_new_callees: bool,
) -> R<Vec<LoweredDirtyFn>> {
    let prior = &on_prior.prior;
    // Build a lightweight scratch `ModuleBuf` mirroring `base_mod`'s existing tables (`FuncId`s, rodata, data,
    // imports, TLVs) so any reference to an existing item resolves to its exact live offset/id.
    let host_ctx = MetalContext::host_only();
    let mut scratch_mod = ModuleBuf::new(
        &host_ctx,
        Caps {
            ops: (targets.len() * 16384).clamp(65536, 1 << 20),
            funcs: (prior.n_funcs + 64).max(256),
            blocks: (targets.len() * 2048).clamp(4096, 1 << 16),
        },
    )?;
    scratch_mod.n_funcs = prior.n_funcs;
    scratch_mod.rodata = base_mod.rodata.clone();
    scratch_mod.data = base_mod.data.clone();
    scratch_mod.tdata = base_mod.tdata.clone();
    scratch_mod.imports = base_mod.imports.clone();
    scratch_mod.tlvs = base_mod.tlvs.clone();
    let base_n_funcs = scratch_mod.n_funcs;
    let base_rodata_len = scratch_mod.rodata.len();
    let base_data_len = scratch_mod.data.len();
    let base_tdata_len = scratch_mod.tdata.len();
    let base_imports_len = scratch_mod.imports.len();
    let base_tlvs_len = scratch_mod.tlvs.len();

    cx.statics.extend(prior.statics.iter().map(|(&d, &o)| (d, o)));
    cx.dirty_base_rodata = base_rodata_len;
    // Seed string-literal interner from `base_mod.rodata_items` so existing literals reuse their live offsets.
    for &(off, len, _) in &base_mod.rodata_items {
        let lo = off as usize;
        let hi = lo.saturating_add(len as usize);
        if hi <= base_mod.rodata.len() {
            let bytes = &base_mod.rodata[lo..hi];
            if !cx.strs.contains_key(bytes) {
                cx.strs.insert(bytes.to_vec(), off);
            }
        }
    }
    if cx.prov.is_some() {
        cx.prepare_adt_table()?;
    }
    cx.dirty_locs = reconstruct_dirty_locs(cx, base_mod);

    let policy = OptPolicy::for_mode(opt_mode, false);
    let is_x86 = target.arch == concorde_load::Arch::X86_64;
    let mut out = Vec::with_capacity(targets.len());

    let check_side_effects = |scratch_mod: &ModuleBuf, symbol: &str| -> R<()> {
        if scratch_mod.data.len() > base_data_len
            || scratch_mod.tdata.len() > base_tdata_len
            || scratch_mod.imports.len() > base_imports_len
            || scratch_mod.tlvs.len() > base_tlvs_len
            || !scratch_mod.relocs.is_empty()
            || !scratch_mod.tdata_relocs.is_empty()
        {
            return Err(format!(
                "lower_dirty_fns: `{symbol}` introduced new data/tdata/import/tlv/reloc entries (data +{}, tdata +{}, imports +{}, tlvs +{}, relocs {}, tdata_relocs {})",
                scratch_mod.data.len() - base_data_len,
                scratch_mod.tdata.len() - base_tdata_len,
                scratch_mod.imports.len() - base_imports_len,
                scratch_mod.tlvs.len() - base_tlvs_len,
                scratch_mod.relocs.len(),
                scratch_mod.tdata_relocs.len(),
            ));
        }
        Ok(())
    };

    let finish_one = |scratch_mod: &mut ModuleBuf,
                      def: u32,
                      fid: u32,
                      symbol: String,
                      op_start: usize,
                      raw_start: usize,
                      is_new: bool|
     -> R<LoweredDirtyFn> {
        let op_end = scratch_mod.n_ops;
        if scratch_mod.has_nonnull {
            // (Patched functions come from the stencils.)
            scratch_mod.clear_nonnull(op_start..op_end);
        }
        let mut fops = scratch_mod.ops.as_slice()[op_start..op_end].to_vec();
        if raw_start > 0 {
            for op in &mut fops {
                if op.code == OP_RAW_A64 {
                    op.a = op.a.saturating_sub(raw_start as u32);
                }
            }
        }
        // Carry genuinely new rodata for this function independently relative to `base_rodata_len`.
        let extra_rodata = if scratch_mod.rodata.len() > base_rodata_len {
            let v = scratch_mod.rodata[base_rodata_len..].to_vec();
            scratch_mod.rodata.truncate(base_rodata_len);
            v
        } else {
            Vec::new()
        };
        let mut block_first = localize_fn_blocks(
            &mut fops,
            &scratch_mod.block_first_op.as_slice()[..scratch_mod.n_blocks],
            op_start,
        )?;
        if policy.peephole && fops.len() > 2 {
            let fn_blocks: Vec<u32> = (0..block_first.len() as u32).collect();
            let new_len = crate::peephole::optimize_single_fn(
                &mut fops,
                &fn_blocks,
                &mut block_first,
                0,
                policy.peephole_unlimited,
                is_x86,
                policy.mid_opt,
            );
            fops.truncate(new_len);
        }
        let raw_a64 = scratch_mod.raw_a64[raw_start..].to_vec();
        let sh = sym_hash(&symbol);
        Ok(LoweredDirtyFn {
            def,
            fid,
            symbol,
            sym_hash: sh,
            ops: fops,
            block_first,
            raw_a64,
            extra_rodata,
            base_rodata_len: base_rodata_len as u32,
            is_new,
        })
    };

    for (def, fid, symbol) in targets {
        let op_start = scratch_mod.n_ops;
        let raw_start = scratch_mod.raw_a64.len();
        scratch_mod.rodata.truncate(base_rodata_len);
        Fx::lower_key(cx, &mut scratch_mod, &Key::item(def, vec![]), FuncId(fid))?;

        let new_cnt = scratch_mod.n_funcs.saturating_sub(base_n_funcs);
        if new_cnt > 0 && (!allow_new_callees || new_cnt > MAX_NEW_DIRTY_CALLEES) {
            let names: Vec<String> = cx.queue.iter().take(6).map(|k| crate::worklist::describe(cx, k)).collect();
            return Err(format!(
                "lower_dirty_fns: `{symbol}` introduced {new_cnt} new callee/instance(s) [{}]",
                names.join(", "),
            ));
        }
        check_side_effects(&scratch_mod, &symbol)?;
        out.push(finish_one(&mut scratch_mod, def, fid, symbol, op_start, raw_start, false)?);
    }

    // Drain up to `MAX_NEW_DIRTY_CALLEES` newly queued helper/closure callees (`fid >= base_n_funcs`) so
    // `patch_macho_ir_fns` can place them directly into the `__TEXT` code cave.
    let mut qi = 0usize;
    while qi < cx.queue.len() {
        let key = cx.queue[qi].clone();
        qi += 1;
        let Some(&fid) = cx.fids.get(&key) else {
            return Err(format!("lower_dirty_fns: queued callee `{}` missing FuncId", crate::worklist::describe(cx, &key)));
        };
        if (fid.0 as usize) < base_n_funcs {
            continue;
        }
        let symbol = format!("__inc_new_{}_{}", fid.0, crate::worklist::describe(cx, &key));
        let op_start = scratch_mod.n_ops;
        let raw_start = scratch_mod.raw_a64.len();
        scratch_mod.rodata.truncate(base_rodata_len);
        Fx::lower_key(cx, &mut scratch_mod, &key, fid)?;
        let new_cnt = scratch_mod.n_funcs.saturating_sub(base_n_funcs);
        if new_cnt > MAX_NEW_DIRTY_CALLEES {
            let names: Vec<String> = cx.queue.iter().take(6).map(|k| crate::worklist::describe(cx, k)).collect();
            return Err(format!(
                "lower_dirty_fns: `{symbol}` exceeded {MAX_NEW_DIRTY_CALLEES} new callees ({new_cnt}) [{}]",
                names.join(", "),
            ));
        }
        check_side_effects(&scratch_mod, &symbol)?;
        out.push(finish_one(&mut scratch_mod, key.def, fid.0, symbol, op_start, raw_start, true)?);
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn localize_fn_blocks_and_live_jit_patch_ir_fn() {
        // Simulate a dirty function sitting at global op offset `100` referencing global blocks `7` and `9`
        // (including conditional branch `OP_JMP_EQ`, unconditional `OP_BR`, and `OP_CALL` landing pad).
        let fn_start = 100usize;
        let mut global_block_first = vec![0u32; 12];
        global_block_first[7] = 105; // local offset 5
        global_block_first[9] = 107; // local offset 7

        // fn f(x: i64) -> i64 { if x == 0 { 111 } else { 222 } }
        let mut ops = vec![
            Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 0, a: 48, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 0, d: 16, a: 0, b: 0 },
            Op { code: OP_CONST, ty: TY_I64, flags: 0, d: 24, a: 0, b: 0 },
            Op { code: OP_JMP_EQ, ty: TY_I64, flags: 0, d: 7, a: 16, b: 24 },
            Op { code: OP_BR, ty: TY_I8, flags: 0, d: 0, a: 9, b: 0 },
            // local 5 (global block 7):
            Op { code: OP_CONST, ty: TY_I64, flags: 0, d: 32, a: 111, b: 0 },
            Op { code: OP_RETI, ty: TY_I64, flags: 0, d: 0, a: 32, b: 0 },
            // local 7 (global block 9):
            Op { code: OP_CONST, ty: TY_I64, flags: 0, d: 32, a: 222, b: 0 },
            Op { code: OP_RETI, ty: TY_I64, flags: 0, d: 0, a: 32, b: 0 },
        ];
        let local_first = localize_fn_blocks(&mut ops, &global_block_first, fn_start).unwrap();
        assert_eq!(local_first, vec![5, 7]);
        assert_eq!(ops[3].d, 0);
        assert_eq!(ops[4].a, 1);

        let dirty = LoweredDirtyFn {
            def: 42,
            fid: 0,
            symbol: "_hot_fn".into(),
            sym_hash: sym_hash("_hot_fn"),
            ops,
            block_first: local_first,
            raw_a64: Vec::new(),
            extra_rodata: Vec::new(),
            base_rodata_len: 0,
            is_new: false,
        };
        let patched = dirty.as_patched();
        assert_eq!(patched.sym_hash, dirty.sym_hash);
        assert_eq!(patched.block_first, &[5, 7]);
        assert!(patched.extra_rodata.is_empty());
        assert_eq!(patched.base_rodata_len, 0);

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            use concorde_codegen::jit::{JitConfig, JitImage};
            let ctx = MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 32, funcs: 4, blocks: 8 }).unwrap();
            let f0 = m.declare_func();
            m.func_first_op.as_mut_slice()[f0.0 as usize] = 0;
            m.rodata = b"old_ro\0\0".to_vec();
            m.push(Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 0, a: 48, b: 0 });
            m.push(Op { code: OP_CONST, ty: TY_I64, flags: 0, d: 16, a: 999, b: 0 });
            m.push(Op { code: OP_RETI, ty: TY_I64, flags: 0, d: 0, a: 16, b: 0 });
            m.names = vec!["_hot_fn".into()];
            m.exports = vec![("_hot_fn".into(), f0.0)];

            let mut jit = JitImage::load(&m, JitConfig::default()).unwrap();
            assert_eq!(jit.call_i64(dirty.sym_hash, 0, 0).unwrap(), 999);
            let rep = jit.patch_ir_fn(dirty.sym_hash, &dirty.ops, &dirty.block_first, &dirty.raw_a64).unwrap();
            assert!(rep.bytes_written > 0);
            assert_eq!(jit.call_i64(dirty.sym_hash, 0, 0).unwrap(), 111);
            assert_eq!(jit.call_i64(dirty.sym_hash, 7, 0).unwrap(), 222);

            // Also verify `patch_ir_fn_with_rodata` carrying brand-new `extra_rodata` past `base_rodata_len = 8`:
            let base_ro = m.rodata.len() as u32;
            let extra_ro = 0x1122_3344_5566_7788u64.to_le_bytes().to_vec();
            let ro_ops = vec![
                Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 0, a: 48, b: 0 },
                Op { code: OP_GLOBALADDR, ty: TY_PTR, flags: 1, d: 16, a: base_ro, b: 0 },
                Op { code: OP_LOAD, ty: TY_I64, flags: 0, d: 24, a: 16, b: 0 },
                Op { code: OP_RETI, ty: TY_I64, flags: 0, d: 0, a: 24, b: 0 },
            ];
            let dirty_ro = LoweredDirtyFn {
                def: 42,
                fid: 0,
                symbol: "_hot_fn".into(),
                sym_hash: dirty.sym_hash,
                ops: ro_ops,
                block_first: Vec::new(),
                raw_a64: Vec::new(),
                extra_rodata: extra_ro,
                base_rodata_len: base_ro,
                is_new: false,
            };
            let p_ro = dirty_ro.as_patched();
            assert_eq!(p_ro.extra_rodata.len(), 8);
            assert_eq!(p_ro.base_rodata_len, base_ro);
            jit.patch_ir_fn_with_rodata(
                dirty_ro.sym_hash,
                &dirty_ro.ops,
                &dirty_ro.block_first,
                &dirty_ro.raw_a64,
                &dirty_ro.extra_rodata,
                dirty_ro.base_rodata_len,
            )
            .unwrap();
            assert_eq!(jit.call_i64(dirty_ro.sym_hash, 0, 0).unwrap() as u64, 0x1122_3344_5566_7788u64);
        }
    }

    #[test]
    fn prior_pack_round_trips_bit_exact_and_detects_corruption() {
        use concorde_ty::consts::{tk, ty};
        let mut ents = vec![[0u32; 4]; ty::N_PRESEEDED as usize];
        ents[ty::BOOL as usize] = [tk::BOOL, 0, 0, 0];
        ents[ty::UINT0 as usize] = [tk::UINT, 0, 0, 0];
        let mut tcx = Tcx::from_view(TyView { ents: &ents, pool: &[0], n_types: ents.len() }, 1);
        let p_u8 = tcx.mk(tk::PTR_CONST, ty::UINT0, 0);
        let prefix = Prefix::of(&tcx);
        let form0: Arc<[u32]> = Arc::from([0, 42, p_u8]);
        let mut by_hash = crate::prior::FormIndex::with_capacity(1);
        by_hash.push(crate::shards::form_hash(&form0), 0);
        let mut statics = FxMap::default();
        statics.insert(10, 64);
        let mut init_of = FxMap::default();
        init_of.insert(10, 1);
        let mut val_of = FxMap::default();
        val_of.insert(10, true);
        let mut vt = FxMap::default();
        vt.insert(128, vec![0, 1]);
        let prior = Prior {
            tcx,
            prefix,
            forms: vec![form0.clone()],
            by_hash,
            fid: vec![1],
            items: vec![(7, 0)],
            keys: vec![PKey::Item(7), PKey::Form(0), PKey::None],
            statics,
            init_of,
            val_of,
            logs: vec![(Refs::from_parts(vec![Ev::Func(0), Ev::Static(10), Ev::Vtable(128)], vt), Shift {
                base_funcs: 1,
                map: vec![1, 2],
            })],
            lowered: vec![Some((0, 0, 2)), None],
            stubs: vec![Stub {
                class: class::FN,
                reason: "test".into(),
                reachable: false,
                user: true,
                name: "demo::f".into(),
                fid: 1,
            }],
            what: vec![What { kind: 0, def: 7, owner: u32::MAX }],
            ok: [1, 2, 3, 4, 5, 6],
            stubbed: [0, 1, 0, 0, 0, 0],
            tls_zeroed: vec!["TLS0".into()],
            ext_calls: vec![3],
            n_funcs: 2,
            settings: Settings {
                target: TargetSpec::HOST,
                panic_handler: Some(99),
                global_alloc: None,
                exports: true,
                panic_abort: false,
                user_ovf: true,
                opt_mode: crate::opt_mode::O2,
            },
            adts: Some(Arc::new(AdtTable::default())),
            attr_bits: vec![0, 0x1234_5678, 0],
            sig_consts: Arc::default(),
        };

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 32, funcs: 8, blocks: 8 }).unwrap();
        let f0 = m.declare_func();
        let b0 = m.new_block();
        m.func_first_op.as_mut_slice()[f0.0 as usize] = 0;
        m.block_first_op.as_mut_slice()[b0.0 as usize] = 1;
        m.push(Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 0, a: 32, b: 0 });
        m.push(Op { code: OP_CONST, ty: TY_I64, flags: 0, d: 16, a: 77, b: 0 });
        m.push(Op { code: OP_RETI, ty: TY_I64, flags: 0, d: 0, a: 16, b: 0 });
        m.entry_func = f0.0;
        m.rodata = b"hello\0".to_vec();
        m.data = vec![1, 2, 3, 4, 5, 6, 7, 8];
        m.imports = vec!["_malloc".into()];
        m.dylibs = vec!["/usr/lib/libz.dylib".into()];
        m.import_lib.insert("_malloc".into(), 1);
        m.relocs.push(Reloc { at: 0, target: RelocTarget::Func(f0), addend: 4 });
        m.tlvs.push(Tlv { zero: false, off: 0 });
        m.tdata = vec![9, 10, 11, 12];
        m.tdata_relocs.push(Reloc { at: 0, target: RelocTarget::Rodata(0), addend: 0 });
        m.tbss_len = 16;
        m.personality = Some((f0, 8));
        m.data_items.push((0, 8));
        m.measured = Some(Box::new(Measured {
            lo: 0,
            hi: 3,
            funcs: vec![MeasuredFn { first: 0, id: 0, words: 6, pads: false, refs: (0, 0, 1) }],
            refs: vec![vec![0]],
        }));
        m.names = vec!["_demo".into()];
        m.exports = vec![("_demo".into(), 0)];
        m.data_exports = vec![("_DATA0".into(), 0)];
        m.init_array = Some(8);
        m.link_files = vec![PathBuf::from("/tmp/libfoo.a")];
        m.vtable_method_relocs = vec![(0, 55)];
        m.virt_called = vec![false, true];
        m.raw_a64 = vec![0xD503_201F];
        m.rodata_items = vec![(0, 6, 0)];
        m.compact_eh = true;

        let bytes = PriorPack::to_bytes(&prior, &m);
        // Determinism check: identical re-serialization.
        assert_eq!(bytes, PriorPack::to_bytes(&prior, &m));

        let dir = std::env::temp_dir().join(format!("concorde-prior-pack-test-{}", std::process::id()));
        let path = dir.join("std.cpack");
        PriorPack::save(&path, &prior, &m).unwrap();
        assert_eq!(PriorPack::peek_settings(&path).unwrap(), prior.settings);

        let (p2, m2) = PriorPack::load_with_caps(&path, None, Caps { ops: 64, funcs: 16, blocks: 16 }).unwrap();
        let (p_dirty, m_dirty) = PriorPack::load_for_dirty_patch(&path).unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!(p2.settings, prior.settings);
        assert_eq!(p2.tcx.to_ents_vec(), prior.tcx.to_ents_vec());
        assert_eq!(p2.tcx.to_pool_vec(), prior.tcx.to_pool_vec());
        assert_eq!(p2.forms, prior.forms);
        assert!(p2.by_hash.contains(crate::shards::form_hash(&form0), 0));
        assert_eq!(p2.fid, prior.fid);
        assert_eq!(p2.items, prior.items);
        assert_eq!(p2.statics.get(&10), Some(&64));
        assert_eq!(p2.ok, prior.ok);
        assert_eq!(p2.stubbed, prior.stubbed);
        assert_eq!(p2.ext_calls, prior.ext_calls);
        assert_eq!(p2.n_funcs, prior.n_funcs);
        assert!(p2.adts.is_some());
        assert_eq!(p2.attr_bits, prior.attr_bits);

        assert_eq!(m2.n_ops, m.n_ops);
        assert!(m2.ops.len() >= m.n_ops + 64);
        assert_eq!(&m2.ops.as_slice()[..m2.n_ops], &m.ops.as_slice()[..m.n_ops]);
        assert_eq!(&m2.func_first_op.as_slice()[..m2.n_funcs], &m.func_first_op.as_slice()[..m.n_funcs]);
        assert_eq!(&m2.block_first_op.as_slice()[..m2.n_blocks], &m.block_first_op.as_slice()[..m.n_blocks]);
        assert_eq!(m2.rodata, m.rodata);
        assert_eq!(m2.data, m.data);
        assert_eq!(m2.imports, m.imports);
        assert_eq!(m2.dylibs, m.dylibs);
        assert_eq!(m2.raw_a64, m.raw_a64);
        assert_eq!(m2.rodata_items, m.rodata_items);
        assert_eq!(m2.compact_eh, m.compact_eh);
        assert_eq!(m2.exports, m.exports);
        assert_eq!(m2.init_array, m.init_array);
        assert_eq!(m2.names, m.names);

        // Verify `load_for_dirty_patch` populates every dirty-essential field and skips the cold tail.
        assert_eq!(p_dirty.settings, prior.settings);
        assert_eq!(p_dirty.tcx.to_ents_vec(), prior.tcx.to_ents_vec());
        assert_eq!(p_dirty.tcx.to_pool_vec(), prior.tcx.to_pool_vec());
        assert_eq!(p_dirty.forms, prior.forms);
        assert!(p_dirty.by_hash.contains(crate::shards::form_hash(&form0), 0));
        assert_eq!(p_dirty.fid, prior.fid);
        assert_eq!(p_dirty.items, prior.items);
        assert_eq!(p_dirty.statics.get(&10), Some(&64));
        assert_eq!(p_dirty.init_of.get(&10), Some(&1));
        assert_eq!(p_dirty.val_of.get(&10), Some(&true));
        assert_eq!(p_dirty.n_funcs, prior.n_funcs);
        assert!(p_dirty.adts.is_some());
        assert_eq!(p_dirty.attr_bits, prior.attr_bits);
        assert!(p_dirty.logs.is_empty());
        assert!(p_dirty.keys.is_empty());
        assert!(p_dirty.stubs.is_empty());

        assert_eq!(m_dirty.n_funcs, m.n_funcs);
        assert_eq!(m_dirty.n_ops, 0);
        assert_eq!(m_dirty.n_blocks, 0);
        assert_eq!(m_dirty.rodata, m.rodata);
        assert_eq!(m_dirty.data, m.data);
        assert_eq!(m_dirty.tdata, m.tdata);
        assert_eq!(m_dirty.imports, m.imports);
        assert_eq!(m_dirty.dylibs, m.dylibs);
        assert_eq!(m_dirty.import_lib, m.import_lib);
        assert_eq!(m_dirty.relocs.len(), m.relocs.len());
        assert_eq!(m_dirty.tlvs.len(), m.tlvs.len());
        assert_eq!(m_dirty.rodata_items, m.rodata_items);
        assert_eq!(m_dirty.data_items, m.data_items);
        assert_eq!(m_dirty.names, m.names);
        assert!(m_dirty.measured.is_none());
        assert!(m_dirty.exports.is_empty());

        // Prove `from_bytes_for_dirty_patch` never reads `[full_tail_off..footer_off]` or checksum: overwrite them
        // with `0xFF` and verify dirty load still succeeds identically while full `from_bytes` rejects it.
        let footer_off = bytes.len() - FOOTER_LEN;
        let full_tail_off = u64::from_le_bytes(bytes[footer_off + 8..bytes.len() - 8].try_into().unwrap()) as usize;
        assert!(full_tail_off > HEADER_LEN && full_tail_off < footer_off);
        let mut poison_tail = bytes.clone();
        poison_tail[full_tail_off..footer_off].fill(0xFF);
        poison_tail[bytes.len() - 8..].fill(0xFF);
        let (p_pt, m_pt) = PriorPack::from_bytes_for_dirty_patch(&poison_tail).unwrap();
        assert_eq!(p_pt.forms, prior.forms);
        assert_eq!(p_pt.items, prior.items);
        assert_eq!(m_pt.names, m.names);
        assert_eq!(m_pt.rodata, m.rodata);
        assert_eq!(m_pt.n_ops, 0);
        assert!(PriorPack::from_bytes(&poison_tail, None).is_err());

        // Verify hardware CRC32C matches software Castagnoli table bit-for-bit across arbitrary split boundaries.
        let sw = crc32c_sw(!0u32, &bytes);
        let hw = crc32c_update(!0u32, &bytes);
        assert_eq!(hw, sw);
        let mut split = !0u32;
        for ch in bytes.chunks(13) {
            split = crc32c_update(split, ch);
        }
        assert_eq!(split, sw);

        // Verify streaming `PriorPack::save` produces bit-for-bit identical bytes to `PriorPack::to_bytes`.
        let save_path = std::env::temp_dir().join(format!("concorde_prior_stream_test_{}.cpack", std::process::id()));
        PriorPack::save(&save_path, &prior, &m).unwrap();
        let disk_bytes = std::fs::read(&save_path).unwrap();
        assert_eq!(disk_bytes, bytes);
        let (p_disk, m_disk) = PriorPack::load(&save_path, None).unwrap();
        assert_eq!(p_disk.forms, prior.forms);
        assert_eq!(m_disk.n_ops, m.n_ops);
        let _ = std::fs::remove_file(&save_path);

        // Tamper detection.
        let mut bad = bytes.clone();
        bad[20] ^= 0x5A;
        assert!(PriorPack::from_bytes(&bad, None).is_err());
        let mut bad_magic = bytes;
        bad_magic[0] = b'X';
        assert!(PriorPack::from_bytes(&bad_magic, None).is_err());
    }

    #[test]
    fn wave136_prior_pack_sig_consts_roundtrip_and_version_guard() {
        use concorde_check::ast::Body;

        let tcx = Tcx::from_view(TyView { ents: &[[0; 4], [1, 2, 3, 4]], pool: &[0, 99], n_types: 2 }, 2);
        let mut sc_map: FxMap<(u32, u32), Arc<TypedBody>> = FxMap::default();
        let make_tb = |def: u32, ret: u32| -> Arc<TypedBody> {
            Arc::new(TypedBody {
                def,
                body: Body::default(),
                ty: vec![ret],
                pexp: vec![0],
                ret,
                ..TypedBody::default()
            })
        };
        sc_map.insert((42, 7), make_tb(42, 11));
        sc_map.insert((120, 3), make_tb(120, 19));

        let mut prior = Prior {
            tcx,
            prefix: Prefix { types: 2, pool: 2 },
            forms: Vec::new(),
            by_hash: crate::prior::FormIndex::default(),
            fid: Vec::new(),
            items: vec![(42, 0), (120, 1)],
            keys: vec![PKey::Item(42), PKey::Item(120)],
            statics: FxMap::default(),
            init_of: FxMap::default(),
            val_of: FxMap::default(),
            logs: Vec::new(),
            lowered: vec![None, None],
            stubs: Vec::new(),
            what: vec![What::NONE; 2],
            ok: [0; class::N],
            stubbed: [0; class::N],
            tls_zeroed: Vec::new(),
            ext_calls: Vec::new(),
            n_funcs: 2,
            settings: Settings {
                target: TargetSpec::HOST,
                panic_handler: None,
                global_alloc: None,
                exports: false,
                panic_abort: false,
                user_ovf: false,
                opt_mode: crate::opt_mode::FAST,
            },
            adts: Some(Arc::new(AdtTable::default())),
            attr_bits: vec![0; 4],
            sig_consts: Arc::new(sc_map),
        };
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 8, funcs: 4, blocks: 4 }).unwrap();
        let _ = m.declare_func();
        let _ = m.declare_func();
        m.names = vec!["_f0".into(), "_f1".into()];

        let bytes = PriorPack::to_bytes(&prior, &m);
        // Full load + dirty-only load must both preserve `sig_consts` bit-exact.
        let (p_full, _) = PriorPack::from_bytes(&bytes, None).unwrap();
        assert_eq!(p_full.sig_consts.len(), 2);
        assert_eq!(p_full.sig_consts.get(&(42, 7)).map(|tb| (tb.def, tb.ret)), Some((42, 11)));
        assert_eq!(p_full.sig_consts.get(&(120, 3)).map(|tb| (tb.def, tb.ret)), Some((120, 19)));

        let (p_dirty, _) = PriorPack::from_bytes_for_dirty_patch(&bytes).unwrap();
        assert_eq!(p_dirty.sig_consts.len(), 2);
        assert_eq!(p_dirty.sig_consts.get(&(42, 7)).map(|tb| (tb.def, tb.ret)), Some((42, 11)));
        assert_eq!(p_dirty.sig_consts.get(&(120, 3)).map(|tb| (tb.def, tb.ret)), Some((120, 19)));

        // Old v6 magic (`CCPR\x00\x06\x00\x00`) must be rejected cleanly.
        let mut v6 = bytes;
        v6[5] = 6;
        assert!(PriorPack::from_bytes(&v6, None).is_err());
        assert!(PriorPack::from_bytes_for_dirty_patch(&v6).is_err());

        // `prune_to_prefix` must drop workspace `sig_consts` (`owner >= max_prefix_def`) while keeping prefix entries.
        prior.prune_to_prefix(100);
        assert_eq!(prior.sig_consts.len(), 1);
        assert!(prior.sig_consts.contains_key(&(42, 7)));
        assert!(!prior.sig_consts.contains_key(&(120, 3)));
    }
}
