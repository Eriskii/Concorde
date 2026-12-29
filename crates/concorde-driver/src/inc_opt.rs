//! Stateless function- & SCC-level incremental `-O3` Fat-LTO optimizer (`P1-1B`).
//!
//! Strictly stateless disk-backed design (NO background daemon, NO FSEvents watcher):
//! 1. Lifts pre-opt `ModuleBuf` functions into typed `SsaFn`s in parallel (`LiftView`).
//! 2. Builds the direct call graph (`CallGraph`) and runs Tarjan's SCC decomposition in bottom-up
//!    topological order (callees before callers).
//! 3. Computes a canonical BLAKE3-256 [`FnBodyHash`] for each function that normalizes direct calls,
//!    function addresses, and external imports by **symbol name** (never raw `FuncId` or import index),
//!    so inserting/removing unrelated functions never invalidates unchanged SCCs.
//! 4. Computes a transitive per-SCC [`FnOptKey`] combining `INC_OPT_ABI_VERSION`, `OptConfig`,
//!    `global_abi_pin_hash`, member canonical body hashes, and external callee [`FnOptSummary`] digests.
//! 5. Probes `.concorde-inc-opt/` (`IncOptStore`, CRC32-verified, atomic temp+`rename(2)` writes):
//!    - **Hit**: symbolically rebinds all [`NativeReloc`]s (all 18 ARM64/x86_64 variants) to the
//!      current module's `FuncId`/import indices and skips `inline` + `mid` + `back` completely!
//!    - **Miss**: runs selective SCC optimization (`mem2reg -> sroa -> sccp -> gvn -> inline ->
//!      mem_opt -> loop_opt -> layout -> emit_a64/x64`), summarizes, and caches atomically.

use crate::store::{Blake3Ext, Blake3Hasher, blake3_256, crc32c, write_file_atomic};
use concorde_codegen::ir::{ModuleBuf, NativeCallSite, NativeFn, NativeReloc, NativeUnwind};
use concorde_cpu::FxMap;
use concorde_load::MappedFile;
use concorde_opt::ir::{
    AbiReg, Block, CallTarget, GlobalKind, Inst, Phi, SsaFn, Terminator, ValSet,
};
use concorde_opt::{OptConfig, OptTarget};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Binary ABI & format version baked into every [`FnOptKey`].
pub const INC_OPT_ABI_VERSION: u32 = 1;

/// Magic header for batched `.ccoptpack` cache files (`CCOPK1`).
const PACK_MAGIC: &[u8; 8] = b"CCOPK\x01\x00\x00";

/// Fixed `.ccoptpack` header: 8B magic + 4B n_entries + 4B index_off + 4B reserved + 4B crc32c = 24B.
const PACK_HEADER_LEN: usize = 24;

/// Index entry size inside `.ccoptpack`: 32B key + 4B payload_off + 4B payload_len = 40B.
const PACK_INDEX_ENTRY_LEN: usize = 40;

/// Maximum cached entries retained per `.ccoptpack` before evicting oldest keys.
const PACK_MAX_ENTRIES: usize = 100_000;

// ---------------------------------------------------------------------------
// Keys, Module Section Hashes & Summaries
// ---------------------------------------------------------------------------

/// Canonical 256-bit BLAKE3 content hash of a pre-opt `SsaFn` (symbol-normalized).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct FnBodyHash(pub [u8; 32]);

/// Transitive 256-bit BLAKE3 cache key for one function inside its SCC.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct FnOptKey(pub [u8; 32]);

/// Content hashes of module-level data sections referenced by `GlobalKind::{Rodata, Data, Tls}`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ModuleSectionHashes {
    pub rodata_hash: [u8; 32],
    pub data_hash: [u8; 32],
    pub tdata_hash: [u8; 32],
}

impl ModuleSectionHashes {
    pub fn from_module(m: &ModuleBuf) -> Self {
        Self {
            rodata_hash: blake3_256(&m.rodata),
            data_hash: blake3_256(&m.data),
            tdata_hash: blake3_256(&m.tdata),
        }
    }
}

/// Compact interprocedural summary stored alongside every cached function so callers detect
/// callee body/cost/attribute/clobber changes without re-optimizing unchanged callees.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FnOptSummary {
    pub body_hash: [u8; 32],
    pub post_opt_hash: [u8; 32],
    pub inst_count: u32,
    pub block_count: u32,
    pub inline_cost: u32,
    pub flags: u16,
    pub clobber_mask: u64,
}

impl FnOptSummary {
    pub const FLAG_HAS_SIDE_EFFECTS: u16 = 1 << 0;
    pub const FLAG_MAY_UNWIND: u16 = 1 << 1;
    pub const FLAG_MAY_READ_MEM: u16 = 1 << 2;
    pub const FLAG_MAY_WRITE_MEM: u16 = 1 << 3;
    pub const FLAG_IS_LEAF: u16 = 1 << 4;
    pub const FLAG_IS_COLD: u16 = 1 << 5;
    pub const FLAG_HAS_SRET: u16 = 1 << 6;
    pub const FLAG_IS_EXPORTED: u16 = 1 << 7;

    /// Canonical BLAKE3-256 digest of this summary (fed into callers' [`FnOptKey`]s).
    pub fn digest(&self) -> [u8; 32] {
        let mut h = Blake3Hasher::new();
        h.update(b"concorde-fn-summary-v1");
        h.update(&self.body_hash);
        h.update(&self.post_opt_hash);
        h.update_u32(self.inst_count);
        h.update_u32(self.block_count);
        h.update_u32(self.inline_cost);
        h.update_u16(self.flags);
        h.update_u64(self.clobber_mask);
        h.finalize()
    }
}

/// Computes an [`FnOptSummary`] for `f` (combining pre-opt `body_hash`, post-opt `post_opt_hash`,
/// structural/effect flags, inline cost estimate, and register clobber mask from `unwind`).
pub fn summarize_ssa_fn(
    f: &SsaFn,
    body_hash: FnBodyHash,
    post_opt_hash: FnBodyHash,
    unwind: Option<NativeUnwind>,
) -> FnOptSummary {
    let mut inst_count = 0u32;
    let mut has_side_effects = false;
    let mut may_unwind = false;
    let mut may_read_mem = false;
    let mut may_write_mem = false;
    let mut has_call = false;

    for b in &f.blocks {
        inst_count = inst_count.saturating_add(b.insts.len() as u32);
        for inst in &b.insts {
            if inst.has_side_effects() {
                has_side_effects = true;
            }
            if inst.may_read_mem() {
                may_read_mem = true;
            }
            if inst.may_write_mem() {
                may_write_mem = true;
            }
            if let Inst::Call(ci) = inst {
                has_call = true;
                if ci.lpad.is_some() || !matches!(ci.target, CallTarget::Direct(_)) {
                    may_unwind = true;
                }
            }
        }
        if matches!(b.term, Terminator::TailCall { .. }) {
            has_call = true;
        }
    }

    let mut flags = 0u16;
    if has_side_effects {
        flags |= FnOptSummary::FLAG_HAS_SIDE_EFFECTS;
    }
    if may_unwind {
        flags |= FnOptSummary::FLAG_MAY_UNWIND;
    }
    if may_read_mem {
        flags |= FnOptSummary::FLAG_MAY_READ_MEM;
    }
    if may_write_mem {
        flags |= FnOptSummary::FLAG_MAY_WRITE_MEM;
    }
    if !has_call {
        flags |= FnOptSummary::FLAG_IS_LEAF;
    }
    if f.is_cold {
        flags |= FnOptSummary::FLAG_IS_COLD;
    }
    if f.has_sret {
        flags |= FnOptSummary::FLAG_HAS_SRET;
    }
    if f.is_exported {
        flags |= FnOptSummary::FLAG_IS_EXPORTED;
    }

    let clobber_mask = unwind.map_or(u64::MAX, |u| {
        (u.saved_gpr_mask as u64)
            | ((u.saved_fpr_mask as u64) << 16)
            | ((u64::from(u.has_fp_lr)) << 24)
            | ((u64::from(u.frameless)) << 25)
            | ((u.frame_bytes as u64) << 32)
    });

    let inline_cost = inst_count.saturating_mul(5).saturating_add((f.blocks.len() as u32).saturating_mul(4));
    FnOptSummary {
        body_hash: body_hash.0,
        post_opt_hash: post_opt_hash.0,
        inst_count,
        block_count: f.blocks.len() as u32,
        inline_cost,
        flags,
        clobber_mask,
    }
}

/// Computes a canonical BLAKE3-256 hash of `OptConfig` (every knob that can affect emitted code).
pub fn hash_opt_config(cfg: &OptConfig) -> [u8; 32] {
    let mut h = Blake3Hasher::new();
    h.update(b"concorde-opt-config-v1");
    h.update_u32(INC_OPT_ABI_VERSION);
    h.update_u8(cfg.opt_mode);
    let target_tag: u8 = match cfg.target {
        OptTarget::Arm64Macos => 1,
        OptTarget::Arm64Linux => 2,
        OptTarget::X86_64Linux => 3,
        OptTarget::X86_64Macos => 4,
    };
    h.update_u8(target_tag);
    h.update_u8(u8::from(cfg.vectorize));
    h.update_u8(u8::from(cfg.fat_lto_inline));
    h.update_u8(u8::from(cfg.hot_cold_layout));
    h.update_u8(u8::from(cfg.elf_lib));
    let xf = cfg.x64_features;
    use concorde_opt::x64::X64Features as F;
    let x64_bits: u32 = u32::from(xf.has(F::SSE3))
        | (u32::from(xf.has(F::SSSE3)) << 1)
        | (u32::from(xf.has(F::SSE41)) << 2)
        | (u32::from(xf.has(F::SSE42)) << 3)
        | (u32::from(xf.has(F::POPCNT)) << 4)
        | (u32::from(xf.has(F::LZCNT)) << 5)
        | (u32::from(xf.has(F::BMI1)) << 6)
        | (u32::from(xf.has(F::BMI2)) << 7)
        | (u32::from(xf.has(F::MOVBE)) << 8)
        | (u32::from(xf.has(F::AVX)) << 9)
        | (u32::from(xf.has(F::AVX2)) << 10)
        | (u32::from(xf.has(F::FMA)) << 11);
    h.update_u32(x64_bits);
    h.finalize()
}

/// Computes module-wide ABI pin hash (compiler identity + target + EH/personality ABI settings).
pub fn global_abi_pin_hash(m: &ModuleBuf, cfg: &OptConfig, compiler_id: u64) -> [u8; 32] {
    let mut h = Blake3Hasher::new();
    h.update(b"concorde-global-abi-pin-v1");
    h.update_u32(INC_OPT_ABI_VERSION);
    h.update_u64(compiler_id);
    h.update(&hash_opt_config(cfg));
    h.update_u8(u8::from(m.compact_eh));
    h.update_u8(u8::from(m.personality.is_some()));
    if let Some((_, p_imp)) = m.personality
        && let Some(name) = m.imports.get(p_imp as usize)
    {
        h.update_len_bytes(name.as_bytes());
    }
    h.finalize()
}

// ---------------------------------------------------------------------------
// Canonical Symbol-Normalized SsaFn Body Hasher
// ---------------------------------------------------------------------------

struct SymbolTables<'a> {
    fn_names: &'a [Box<str>],
    imports: &'a [String],
    unique_fn_names: Vec<bool>,
    unique_imports: Vec<bool>,
    fn_sym_to_id: FxMap<&'a str, u32>,
    import_sym_to_id: FxMap<&'a str, u32>,
}

impl<'a> SymbolTables<'a> {
    fn build(m: &'a ModuleBuf) -> Self {
        let mut fn_counts: FxMap<&'a str, u32> = FxMap::default();
        for n in &m.names {
            if !n.is_empty() {
                *fn_counts.entry(n.as_ref()).or_insert(0) += 1;
            }
        }
        let mut unique_fn_names = vec![false; m.n_funcs];
        let mut fn_sym_to_id: FxMap<&'a str, u32> = FxMap::default();
        for (fid, n) in m.names.iter().enumerate().take(m.n_funcs) {
            if !n.is_empty() && fn_counts.get(n.as_ref()).copied() == Some(1) {
                unique_fn_names[fid] = true;
                fn_sym_to_id.insert(n.as_ref(), fid as u32);
            }
        }

        let mut imp_counts: FxMap<&'a str, u32> = FxMap::default();
        for s in &m.imports {
            if !s.is_empty() {
                *imp_counts.entry(s.as_str()).or_insert(0) += 1;
            }
        }
        let mut unique_imports = vec![false; m.imports.len()];
        let mut import_sym_to_id: FxMap<&'a str, u32> = FxMap::default();
        for (iid, s) in m.imports.iter().enumerate() {
            if !s.is_empty() && imp_counts.get(s.as_str()).copied() == Some(1) {
                unique_imports[iid] = true;
                import_sym_to_id.insert(s.as_str(), iid as u32);
            }
        }

        Self {
            fn_names: &m.names,
            imports: &m.imports,
            unique_fn_names,
            unique_imports,
            fn_sym_to_id,
            import_sym_to_id,
        }
    }

    #[inline]
    fn unique_fn_name(&self, fid: u32) -> Option<&'a str> {
        let i = fid as usize;
        if self.unique_fn_names.get(i).copied().unwrap_or(false) {
            self.fn_names.get(i).map(Box::as_ref)
        } else {
            None
        }
    }

    #[inline]
    fn unique_import_name(&self, iid: u32) -> Option<&'a str> {
        let i = iid as usize;
        if self.unique_imports.get(i).copied().unwrap_or(false) {
            self.imports.get(i).map(String::as_str)
        } else {
            None
        }
    }
}

fn hash_abi_reg(h: &mut Blake3Hasher, reg: AbiReg) {
    match reg {
        AbiReg::Gpr(r) => {
            h.update_u8(1);
            h.update_u8(r);
        }
        AbiReg::GprSext(r) => {
            h.update_u8(2);
            h.update_u8(r);
        }
        AbiReg::Fpr(r) => {
            h.update_u8(3);
            h.update_u8(r);
        }
        AbiReg::Stack { off, packed } => {
            h.update_u8(4);
            h.update_u32(off);
            h.update_u8(u8::from(packed));
        }
    }
}

fn hash_val_set(h: &mut Blake3Hasher, vs: &ValSet) {
    let mut cnt = 0u32;
    for v in vs.iter() {
        h.update_u32(v.0);
        cnt += 1;
    }
    h.update_u32(cnt);
}

fn hash_call_target(h: &mut Blake3Hasher, target: CallTarget, syms: &SymbolTables<'_>) {
    match target {
        CallTarget::Direct(cid) => {
            if let Some(name) = syms.unique_fn_name(cid) {
                h.update_u8(1);
                h.update_len_bytes(name.as_bytes());
            } else {
                h.update_u8(11);
                h.update_u32(cid);
            }
        }
        CallTarget::Ext(imp) => {
            if let Some(name) = syms.unique_import_name(imp) {
                h.update_u8(2);
                h.update_len_bytes(name.as_bytes());
            } else {
                h.update_u8(12);
                h.update_u32(imp);
            }
        }
        CallTarget::Indirect(v) => {
            h.update_u8(3);
            h.update_u32(v.0);
        }
    }
}

#[derive(Default)]
struct SectionUsage {
    rodata: bool,
    data: bool,
    tls: bool,
}

fn hash_inst(h: &mut Blake3Hasher, inst: &Inst, syms: &SymbolTables<'_>, sec: &mut SectionUsage) {
    match *inst {
        Inst::Const { dst, ty, val } => {
            h.update_u8(1);
            h.update_u32(dst.0);
            h.update_u8(ty as u8);
            h.update_u64(val);
        }
        Inst::Const128 { dst, lo, hi } => {
            h.update_u8(2);
            h.update_u32(dst.0);
            h.update_u64(lo);
            h.update_u64(hi);
        }
        Inst::Copy { dst, ty, src } => {
            h.update_u8(3);
            h.update_u32(dst.0);
            h.update_u8(ty as u8);
            h.update_u32(src.0);
        }
        Inst::Param { dst, ty, reg } => {
            h.update_u8(4);
            h.update_u32(dst.0);
            h.update_u8(ty as u8);
            hash_abi_reg(h, reg);
        }
        Inst::StackAddr { dst, slot, off } => {
            h.update_u8(5);
            h.update_u32(dst.0);
            h.update_u32(slot.0);
            h.update_u32(off as u32);
        }
        Inst::GlobalAddr { dst, kind } => {
            h.update_u8(6);
            h.update_u32(dst.0);
            match kind {
                GlobalKind::Data(off) => {
                    sec.data = true;
                    h.update_u8(1);
                    h.update_u32(off);
                }
                GlobalKind::Rodata(off) => {
                    sec.rodata = true;
                    h.update_u8(2);
                    h.update_u32(off);
                }
                GlobalKind::Func(fid) => {
                    if let Some(name) = syms.unique_fn_name(fid) {
                        h.update_u8(3);
                        h.update_len_bytes(name.as_bytes());
                    } else {
                        h.update_u8(13);
                        h.update_u32(fid);
                    }
                }
                GlobalKind::ExtDataGot(imp) => {
                    if let Some(name) = syms.unique_import_name(imp) {
                        h.update_u8(4);
                        h.update_len_bytes(name.as_bytes());
                    } else {
                        h.update_u8(14);
                        h.update_u32(imp);
                    }
                }
                GlobalKind::Tls(tlv) => {
                    sec.tls = true;
                    h.update_u8(5);
                    h.update_u32(tlv);
                }
            }
        }
        Inst::ParamAddr { dst, off } => {
            h.update_u8(7);
            h.update_u32(dst.0);
            h.update_u32(off);
        }
        Inst::IntBin { dst, ty, op, lhs, rhs } => {
            h.update_u8(8);
            h.update_u32(dst.0);
            h.update_u8(ty as u8);
            h.update_u8(op as u8);
            h.update_u32(lhs.0);
            h.update_u32(rhs.0);
        }
        Inst::IntBinImm { dst, ty, op, lhs, imm } => {
            h.update_u8(9);
            h.update_u32(dst.0);
            h.update_u8(ty as u8);
            h.update_u8(op as u8);
            h.update_u32(lhs.0);
            h.update_u64(imm);
        }
        Inst::IntUn { dst, ty, op, src } => {
            h.update_u8(10);
            h.update_u32(dst.0);
            h.update_u8(ty as u8);
            h.update_u8(op as u8);
            h.update_u32(src.0);
        }
        Inst::FltBin { dst, ty, op, lhs, rhs } => {
            h.update_u8(11);
            h.update_u32(dst.0);
            h.update_u8(ty as u8);
            h.update_u8(op as u8);
            h.update_u32(lhs.0);
            h.update_u32(rhs.0);
        }
        Inst::FltUn { dst, ty, op, src } => {
            h.update_u8(12);
            h.update_u32(dst.0);
            h.update_u8(ty as u8);
            h.update_u8(op as u8);
            h.update_u32(src.0);
        }
        Inst::MAdd { dst, ty, lhs, rhs, acc, is_sub } => {
            h.update_u8(13);
            h.update_u32(dst.0);
            h.update_u8(ty as u8);
            h.update_u32(lhs.0);
            h.update_u32(rhs.0);
            h.update_u32(acc.0);
            h.update_u8(u8::from(is_sub));
        }
        Inst::ICmp { dst, ty, op, lhs, rhs } => {
            h.update_u8(14);
            h.update_u32(dst.0);
            h.update_u8(ty as u8);
            h.update_u8(op as u8);
            h.update_u32(lhs.0);
            h.update_u32(rhs.0);
        }
        Inst::ICmpImm { dst, ty, op, lhs, imm } => {
            h.update_u8(15);
            h.update_u32(dst.0);
            h.update_u8(ty as u8);
            h.update_u8(op as u8);
            h.update_u32(lhs.0);
            h.update_u64(imm);
        }
        Inst::FCmp { dst, ty, op, lhs, rhs } => {
            h.update_u8(16);
            h.update_u32(dst.0);
            h.update_u8(ty as u8);
            h.update_u8(op as u8);
            h.update_u32(lhs.0);
            h.update_u32(rhs.0);
        }
        Inst::Select { dst, ty, cond, tval, fval } => {
            h.update_u8(17);
            h.update_u32(dst.0);
            h.update_u8(ty as u8);
            h.update_u32(cond.0);
            h.update_u32(tval.0);
            h.update_u32(fval.0);
        }
        Inst::ZExt { dst, dst_ty, src_ty, src } => {
            h.update_u8(18);
            h.update_u32(dst.0);
            h.update_u8(dst_ty as u8);
            h.update_u8(src_ty as u8);
            h.update_u32(src.0);
        }
        Inst::SExt { dst, dst_ty, src_ty, src } => {
            h.update_u8(19);
            h.update_u32(dst.0);
            h.update_u8(dst_ty as u8);
            h.update_u8(src_ty as u8);
            h.update_u32(src.0);
        }
        Inst::Trunc { dst, dst_ty, src_ty, src } => {
            h.update_u8(20);
            h.update_u32(dst.0);
            h.update_u8(dst_ty as u8);
            h.update_u8(src_ty as u8);
            h.update_u32(src.0);
        }
        Inst::IntToFlt { dst, dst_ty, src_ty, signed, src } => {
            h.update_u8(21);
            h.update_u32(dst.0);
            h.update_u8(dst_ty as u8);
            h.update_u8(src_ty as u8);
            h.update_u8(u8::from(signed));
            h.update_u32(src.0);
        }
        Inst::FltToInt { dst, dst_ty, src_ty, signed, src } => {
            h.update_u8(22);
            h.update_u32(dst.0);
            h.update_u8(dst_ty as u8);
            h.update_u8(src_ty as u8);
            h.update_u8(u8::from(signed));
            h.update_u32(src.0);
        }
        Inst::FpExt { dst, src } => {
            h.update_u8(23);
            h.update_u32(dst.0);
            h.update_u32(src.0);
        }
        Inst::FpTrunc { dst, src } => {
            h.update_u8(24);
            h.update_u32(dst.0);
            h.update_u32(src.0);
        }
        Inst::Bitcast { dst, dst_ty, src } => {
            h.update_u8(25);
            h.update_u32(dst.0);
            h.update_u8(dst_ty as u8);
            h.update_u32(src.0);
        }
        Inst::IntOvf { dst_val, dst_ovf, ty, op, lhs, rhs } => {
            h.update_u8(26);
            h.update_u32(dst_val.0);
            h.update_u32(dst_ovf.0);
            h.update_u8(ty as u8);
            h.update_u8(op as u8);
            h.update_u32(lhs.0);
            h.update_u32(rhs.0);
        }
        Inst::PtrIdx { dst, base, idx, scale } => {
            h.update_u8(27);
            h.update_u32(dst.0);
            h.update_u32(base.0);
            h.update_u32(idx.0);
            h.update_u8(scale);
        }
        Inst::Load { dst, ty, ptr, off } => {
            h.update_u8(28);
            h.update_u32(dst.0);
            h.update_u8(ty as u8);
            h.update_u32(ptr.0);
            h.update_u32(off as u32);
        }
        Inst::LoadIdx { dst, ty, base, idx, scale } => {
            h.update_u8(29);
            h.update_u32(dst.0);
            h.update_u8(ty as u8);
            h.update_u32(base.0);
            h.update_u32(idx.0);
            h.update_u8(scale);
        }
        Inst::Store { ty, ptr, off, val } => {
            h.update_u8(30);
            h.update_u8(ty as u8);
            h.update_u32(ptr.0);
            h.update_u32(off as u32);
            h.update_u32(val.0);
        }
        Inst::StoreIdx { ty, base, idx, scale, val } => {
            h.update_u8(31);
            h.update_u8(ty as u8);
            h.update_u32(base.0);
            h.update_u32(idx.0);
            h.update_u8(scale);
            h.update_u32(val.0);
        }
        Inst::SlotLoad { dst, ty, slot, off } => {
            h.update_u8(32);
            h.update_u32(dst.0);
            h.update_u8(ty as u8);
            h.update_u32(slot.0);
            h.update_u32(off);
        }
        Inst::SlotStore { ty, slot, off, val } => {
            h.update_u8(33);
            h.update_u8(ty as u8);
            h.update_u32(slot.0);
            h.update_u32(off);
            h.update_u32(val.0);
        }
        Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len } => {
            h.update_u8(34);
            h.update_u32(dst_slot.0);
            h.update_u32(dst_off);
            h.update_u32(src_slot.0);
            h.update_u32(src_off);
            h.update_u32(len);
        }
        Inst::MemCpy { dst, src, len } => {
            h.update_u8(35);
            h.update_u32(dst.0);
            h.update_u32(src.0);
            h.update_u32(len);
        }
        Inst::Call(ref ci) => {
            h.update_u8(36);
            hash_call_target(h, ci.target, syms);
            h.update_u32(ci.args.len() as u32);
            for &(reg, ty, v) in &ci.args {
                hash_abi_reg(h, reg);
                h.update_u8(ty as u8);
                h.update_u32(v.0);
            }
            h.update_u32(ci.rets.len() as u32);
            for &(reg, ty, v) in &ci.rets {
                hash_abi_reg(h, reg);
                h.update_u8(ty as u8);
                h.update_u32(v.0);
            }
            match ci.lpad {
                Some(bb) => {
                    h.update_u8(1);
                    h.update_u32(bb.0);
                    h.update_u8(u8::from(ci.lpad_catch));
                }
                None => {
                    h.update_u8(0);
                }
            }
        }
        Inst::AtomicLoad { dst, ty, ord, ptr } => {
            h.update_u8(37);
            h.update_u32(dst.0);
            h.update_u8(ty as u8);
            h.update_u8(ord as u8);
            h.update_u32(ptr.0);
        }
        Inst::AtomicStore { ty, ord, ptr, val } => {
            h.update_u8(38);
            h.update_u8(ty as u8);
            h.update_u8(ord as u8);
            h.update_u32(ptr.0);
            h.update_u32(val.0);
        }
        Inst::AtomicRmw { dst, ty, op, ord, ptr, val } => {
            h.update_u8(39);
            h.update_u32(dst.0);
            h.update_u8(ty as u8);
            h.update_u8(op as u8);
            h.update_u8(ord as u8);
            h.update_u32(ptr.0);
            h.update_u32(val.0);
        }
        Inst::AtomicCas { dst_old, dst_ok, ty, ord, ptr, expected, desired } => {
            h.update_u8(40);
            h.update_u32(dst_old.0);
            h.update_u32(dst_ok.0);
            h.update_u8(ty as u8);
            h.update_u8(ord as u8);
            h.update_u32(ptr.0);
            h.update_u32(expected.0);
            h.update_u32(desired.0);
        }
        Inst::Fence { ord } => {
            h.update_u8(41);
            h.update_u8(ord as u8);
        }
        Inst::Prefetch { ptr, off, write, locality } => {
            h.update_u8(42);
            h.update_u32(ptr.0);
            h.update_u32(off as u32);
            h.update_u8(u8::from(write));
            h.update_u8(locality);
        }
        Inst::VecSplat { dst, elem, src } => {
            h.update_u8(43);
            h.update_u32(dst.0);
            h.update_u8(elem as u8);
            h.update_u32(src.0);
        }
        Inst::VecConst { dst, lo, hi } => {
            h.update_u8(44);
            h.update_u32(dst.0);
            h.update_u64(lo);
            h.update_u64(hi);
        }
        Inst::VecLoad { dst, ptr, off } => {
            h.update_u8(45);
            h.update_u32(dst.0);
            h.update_u32(ptr.0);
            h.update_u32(off as u32);
        }
        Inst::VecStore { ptr, off, val } => {
            h.update_u8(46);
            h.update_u32(ptr.0);
            h.update_u32(off as u32);
            h.update_u32(val.0);
        }
        Inst::VecBin { dst, elem, op, lhs, rhs } => {
            h.update_u8(47);
            h.update_u32(dst.0);
            h.update_u8(elem as u8);
            h.update_u8(op as u8);
            h.update_u32(lhs.0);
            h.update_u32(rhs.0);
        }
        Inst::VecUn { dst, elem, op, src } => {
            h.update_u8(48);
            h.update_u32(dst.0);
            h.update_u8(elem as u8);
            h.update_len_bytes(format!("{op:?}").as_bytes());
            h.update_u32(src.0);
        }
        Inst::VecBsl { dst, mask, tval, fval } => {
            h.update_u8(49);
            h.update_u32(dst.0);
            h.update_u32(mask.0);
            h.update_u32(tval.0);
            h.update_u32(fval.0);
        }
        Inst::VecExtract { dst, dst_ty, elem, vec, lane } => {
            h.update_u8(50);
            h.update_u32(dst.0);
            h.update_u8(dst_ty as u8);
            h.update_u8(elem as u8);
            h.update_u32(vec.0);
            h.update_u8(lane);
        }
        Inst::VecInsert { dst, elem, vec, lane, val } => {
            h.update_u8(51);
            h.update_u32(dst.0);
            h.update_u8(elem as u8);
            h.update_u32(vec.0);
            h.update_u8(lane);
            h.update_u32(val.0);
        }
        Inst::VecLow { dst, elem, val } => {
            h.update_u8(52);
            h.update_u32(dst.0);
            h.update_u8(elem as u8);
            h.update_u32(val.0);
        }
        Inst::VecReduceAdd { dst, dst_ty, elem, vec } => {
            h.update_u8(53);
            h.update_u32(dst.0);
            h.update_u8(dst_ty as u8);
            h.update_u8(elem as u8);
            h.update_u32(vec.0);
        }
        Inst::VecReduce { dst, elem, op, vec } => {
            h.update_u8(54);
            h.update_u32(dst.0);
            h.update_u8(elem as u8);
            h.update_u8(op as u8);
            h.update_u32(vec.0);
        }
        Inst::VecAnyTrue { dst, vec } => {
            h.update_u8(55);
            h.update_u32(dst.0);
            h.update_u32(vec.0);
        }
        Inst::VecFirstTrue { dst, elem, mask } => {
            h.update_u8(56);
            h.update_u32(dst.0);
            h.update_u8(elem as u8);
            h.update_u32(mask.0);
        }
        Inst::VecExt { dst, lo, hi, amt } => {
            h.update_u8(57);
            h.update_u32(dst.0);
            h.update_u32(lo.0);
            h.update_u32(hi.0);
            h.update_u8(amt);
        }
        Inst::VecTbl { dst, table, idx } => {
            h.update_u8(58);
            h.update_u32(dst.0);
            h.update_u32(table.0);
            h.update_u32(idx.0);
        }
    }
}

fn hash_terminator(h: &mut Blake3Hasher, term: &Terminator, syms: &SymbolTables<'_>) {
    match term {
        Terminator::Jump(bb) => {
            h.update_u8(1);
            h.update_u32(bb.0);
        }
        Terminator::BrIf { cond, then_bb, else_bb } => {
            h.update_u8(2);
            h.update_u32(cond.0);
            h.update_u32(then_bb.0);
            h.update_u32(else_bb.0);
        }
        Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } => {
            h.update_u8(3);
            h.update_u8(*ty as u8);
            h.update_u8(*op as u8);
            h.update_u32(lhs.0);
            h.update_u32(rhs.0);
            h.update_u32(then_bb.0);
            h.update_u32(else_bb.0);
        }
        Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } => {
            h.update_u8(4);
            h.update_u8(*ty as u8);
            h.update_u8(*op as u8);
            h.update_u32(lhs.0);
            h.update_u64(*imm);
            h.update_u32(then_bb.0);
            h.update_u32(else_bb.0);
        }
        Terminator::Switch { val, ty, default, cases } => {
            h.update_u8(5);
            h.update_u32(val.0);
            h.update_u8(*ty as u8);
            h.update_u32(default.0);
            h.update_u32(cases.len() as u32);
            for &(v, bb) in cases {
                h.update_u64(v);
                h.update_u32(bb.0);
            }
        }
        Terminator::Ret(vals) => {
            h.update_u8(6);
            h.update_u32(vals.len() as u32);
            for &(reg, ty, v) in vals {
                hash_abi_reg(h, reg);
                h.update_u8(ty as u8);
                h.update_u32(v.0);
            }
        }
        Terminator::TailCall { target, args } => {
            h.update_u8(7);
            hash_call_target(h, *target, syms);
            h.update_u32(args.len() as u32);
            for &(reg, ty, v) in args {
                hash_abi_reg(h, reg);
                h.update_u8(ty as u8);
                h.update_u32(v.0);
            }
        }
        Terminator::Trap => {
            h.update_u8(8);
        }
        Terminator::Unreachable => {
            h.update_u8(9);
        }
    }
}

fn hash_phi(h: &mut Blake3Hasher, phi: &Phi) {
    h.update_u32(phi.dst.0);
    h.update_u8(phi.ty as u8);
    h.update_u32(phi.args.len() as u32);
    for &(bb, v) in &phi.args {
        h.update_u32(bb.0);
        h.update_u32(v.0);
    }
}

fn hash_block(h: &mut Blake3Hasher, b: &Block, syms: &SymbolTables<'_>, sec: &mut SectionUsage) {
    h.update_u16(b.loop_depth);
    h.update_u8(u8::from(b.is_cold));
    h.update_u32(b.phis.len() as u32);
    for phi in &b.phis {
        hash_phi(h, phi);
    }
    h.update_u32(b.insts.len() as u32);
    for inst in &b.insts {
        hash_inst(h, inst, syms, sec);
    }
    hash_terminator(h, &b.term, syms);
}

fn hash_ssa_fn_with_syms(f: &SsaFn, syms: &SymbolTables<'_>, sec_hashes: &ModuleSectionHashes) -> FnBodyHash {
    let mut h = Blake3Hasher::new();
    h.update(b"concorde-ssa-body-v1");
    h.update_u32(f.out_args);
    h.update_u8(u8::from(f.is_cold));
    h.update_u8(u8::from(f.is_exported));
    h.update_u8(u8::from(f.has_sret));

    h.update_u32(f.val_ty.len() as u32);
    for &ty in &f.val_ty {
        h.update_u8(ty as u8);
    }
    h.update_u32(f.params.len() as u32);
    for &(reg, ty, v) in &f.params {
        hash_abi_reg(&mut h, reg);
        h.update_u8(ty as u8);
        h.update_u32(v.0);
    }
    h.update_u32(f.slots.len() as u32);
    for s in &f.slots {
        h.update_u32(s.size);
        h.update_u32(s.align);
        h.update_u8(u8::from(s.escaped));
        h.update_u8(u8::from(s.dead));
    }

    hash_val_set(&mut h, &f.nonnull);
    hash_val_set(&mut h, &f.param_noalias);
    hash_val_set(&mut h, &f.param_readonly);
    h.update_u32(f.param_word_freeze.len() as u32);
    for &(v, mask) in &f.param_word_freeze {
        h.update_u32(v.0);
        h.update_u64(mask);
    }
    hash_val_set(&mut h, &f.ret_bool_vals);
    h.update_u32(f.vec_done.len() as u32);
    for &v in &f.vec_done {
        h.update_u32(v.0);
    }

    let mut sec = SectionUsage::default();
    h.update_u32(f.blocks.len() as u32);
    for b in &f.blocks {
        hash_block(&mut h, b, syms, &mut sec);
    }

    // Mix in section content hashes ONLY when this function actually references that section,
    // so pure functions remain 100% cache-hit across unrelated rodata/data/tls edits.
    h.update_u8(u8::from(sec.rodata));
    if sec.rodata {
        h.update(&sec_hashes.rodata_hash);
    }
    h.update_u8(u8::from(sec.data));
    if sec.data {
        h.update(&sec_hashes.data_hash);
    }
    h.update_u8(u8::from(sec.tls));
    if sec.tls {
        h.update(&sec_hashes.tdata_hash);
    }
    FnBodyHash(h.finalize())
}

/// Direct call graph over lifted `SsaFn`s (`0..n_funcs`).
#[derive(Clone, Debug)]
pub struct CallGraph {
    pub n_funcs: usize,
    pub callees: Vec<Vec<usize>>,
}

impl CallGraph {
    /// Extracts all direct internal call, tail-call, and function-address edges from `fns`.
    pub fn from_ssa_fns(fns: &[Option<SsaFn>]) -> Self {
        let n = fns.len();
        let mut callees = vec![Vec::new(); n];
        for (fid, opt_f) in fns.iter().enumerate() {
            let Some(f) = opt_f.as_ref() else {
                continue;
            };
            let mut edges = Vec::new();
            for b in &f.blocks {
                for inst in &b.insts {
                    if let Inst::Call(ci) = inst
                        && let CallTarget::Direct(cid) = ci.target
                        && (cid as usize) < n
                    {
                        edges.push(cid as usize);
                    }
                }
                if let Terminator::TailCall { target: CallTarget::Direct(cid), .. } = b.term
                    && (cid as usize) < n
                {
                    edges.push(cid as usize);
                }
            }
            edges.sort_unstable();
            edges.dedup();
            callees[fid] = edges;
        }
        Self { n_funcs: n, callees }
    }

    /// Tarjan's strongly connected components algorithm, emitting SCCs in **bottom-up topological
    /// order** (every callee SCC strictly precedes its caller SCCs). Uses an explicit work stack
    /// so arbitrarily deep call graphs never overflow the Rust thread stack.
    pub fn compute_sccs(&self) -> Vec<Vec<usize>> {
        let n = self.n_funcs;
        let mut index = 0u32;
        let mut indices = vec![u32::MAX; n];
        let mut lowlink = vec![0u32; n];
        let mut on_stack = vec![false; n];
        let mut tarjan_stack: Vec<usize> = Vec::with_capacity(n.min(256));
        let mut call_stack: Vec<(usize, usize)> = Vec::with_capacity(n.min(256));
        let mut sccs: Vec<Vec<usize>> = Vec::new();

        for start in 0..n {
            if indices[start] != u32::MAX {
                continue;
            }
            indices[start] = index;
            lowlink[start] = index;
            index += 1;
            tarjan_stack.push(start);
            on_stack[start] = true;
            call_stack.push((start, 0));

            while let Some((v, next_edge)) = call_stack.last_mut() {
                let v = *v;
                if *next_edge < self.callees[v].len() {
                    let w = self.callees[v][*next_edge];
                    *next_edge += 1;
                    if indices[w] == u32::MAX {
                        indices[w] = index;
                        lowlink[w] = index;
                        index += 1;
                        tarjan_stack.push(w);
                        on_stack[w] = true;
                        call_stack.push((w, 0));
                    } else if on_stack[w] {
                        lowlink[v] = lowlink[v].min(indices[w]);
                    }
                } else {
                    call_stack.pop();
                    if let Some(&(parent, _)) = call_stack.last() {
                        lowlink[parent] = lowlink[parent].min(lowlink[v]);
                    }
                    if lowlink[v] == indices[v] {
                        let mut comp = Vec::new();
                        while let Some(w) = tarjan_stack.pop() {
                            on_stack[w] = false;
                            comp.push(w);
                            if w == v {
                                break;
                            }
                        }
                        sccs.push(comp);
                    }
                }
            }
        }
        sccs
    }
}

// ---------------------------------------------------------------------------
// Symbolic Relocations & Zero-Loss CachedNativeFn Codec
// ---------------------------------------------------------------------------

/// Relocation table entry normalized by symbol name for functions & imports so cached machine code
/// rebinds cleanly even when `FuncId` or `import` indices shift across incremental builds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SymbolicReloc {
    CallFunc { word: u32, sym: String, is_tail: bool },
    CallExt { word: u32, sym: String, is_tail: bool },
    FuncAddr { word: u32, sym: String },
    RodataAddr { word: u32, off: u32 },
    DataAddr { word: u32, off: u32 },
    ExtDataGot { word: u32, sym: String },
    TlsAddr { word: u32, tlv: u32 },
    JumpTable { word: u32, jmptab: u32 },
    Arm64TlsLocalExec { word: u32, tlv: u32 },
    Arm64TlsDescGot { word: u32, tlv: u32 },
    X64Rel32Func { off: u32, sym: String, is_tail: bool },
    X64GotRel32Ext { off: u32, sym: String, is_tail: bool },
    X64Rel32Rodata { off: u32, ro_off: u32 },
    X64Rel32Data { off: u32, data_off: u32 },
    X64Rel32JumpTable { off: u32, jmptab: u32 },
    X64TlsLocalExec { off: u32, tlv: u32 },
    X64TlsDescGot { off: u32, tlv: u32 },
    X64TlvDesc { off: u32, tlv: u32 },
}

/// Disk-cached native machine code + symbolic relocations + unwind/LSDA + interprocedural summary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CachedNativeFn {
    pub words: Vec<u32>,
    pub bytes: Vec<u8>,
    pub relocs: Vec<SymbolicReloc>,
    pub unwind: NativeUnwind,
    pub call_sites: Vec<NativeCallSite>,
    pub summary: FnOptSummary,
}

impl CachedNativeFn {
    /// Converts a compiled [`NativeFn`] into a symbol-normalized [`CachedNativeFn`].
    /// Returns `None` if any function or import relocation lacks a unique non-empty symbol name.
    fn from_native(nf: &NativeFn, summary: FnOptSummary, syms: &SymbolTables<'_>) -> Option<Self> {
        let mut relocs = Vec::with_capacity(nf.relocs.len());
        for rel in &nf.relocs {
            let sym_rel = match *rel {
                NativeReloc::CallFunc { word, func, is_tail } => {
                    SymbolicReloc::CallFunc { word, sym: syms.unique_fn_name(func)?.to_string(), is_tail }
                }
                NativeReloc::CallExt { word, import, is_tail } => {
                    SymbolicReloc::CallExt { word, sym: syms.unique_import_name(import)?.to_string(), is_tail }
                }
                NativeReloc::FuncAddr { word, func } => {
                    SymbolicReloc::FuncAddr { word, sym: syms.unique_fn_name(func)?.to_string() }
                }
                NativeReloc::RodataAddr { word, off } => SymbolicReloc::RodataAddr { word, off },
                NativeReloc::DataAddr { word, off } => SymbolicReloc::DataAddr { word, off },
                NativeReloc::ExtDataGot { word, import } => {
                    SymbolicReloc::ExtDataGot { word, sym: syms.unique_import_name(import)?.to_string() }
                }
                NativeReloc::TlsAddr { word, tlv } => SymbolicReloc::TlsAddr { word, tlv },
                NativeReloc::JumpTable { word, jmptab } => SymbolicReloc::JumpTable { word, jmptab },
                NativeReloc::Arm64TlsLocalExec { word, tlv } => SymbolicReloc::Arm64TlsLocalExec { word, tlv },
                NativeReloc::Arm64TlsDescGot { word, tlv } => SymbolicReloc::Arm64TlsDescGot { word, tlv },
                NativeReloc::X64Rel32Func { off, func, is_tail } => {
                    SymbolicReloc::X64Rel32Func { off, sym: syms.unique_fn_name(func)?.to_string(), is_tail }
                }
                NativeReloc::X64GotRel32Ext { off, import, is_tail } => {
                    SymbolicReloc::X64GotRel32Ext { off, sym: syms.unique_import_name(import)?.to_string(), is_tail }
                }
                NativeReloc::X64Rel32Rodata { off, ro_off } => SymbolicReloc::X64Rel32Rodata { off, ro_off },
                NativeReloc::X64Rel32Data { off, data_off } => SymbolicReloc::X64Rel32Data { off, data_off },
                NativeReloc::X64Rel32JumpTable { off, jmptab } => SymbolicReloc::X64Rel32JumpTable { off, jmptab },
                NativeReloc::X64TlsLocalExec { off, tlv } => SymbolicReloc::X64TlsLocalExec { off, tlv },
                NativeReloc::X64TlsDescGot { off, tlv } => SymbolicReloc::X64TlsDescGot { off, tlv },
                NativeReloc::X64TlvDesc { off, tlv } => SymbolicReloc::X64TlvDesc { off, tlv },
            };
            relocs.push(sym_rel);
        }
        Some(Self {
            words: nf.words.clone(),
            bytes: nf.bytes.clone(),
            relocs,
            unwind: nf.unwind,
            call_sites: nf.call_sites.clone(),
            summary,
        })
    }

    /// Rebinds all symbolic relocations against the current module `m`'s symbol tables and validates
    /// section offset bounds. Returns `None` cleanly if any relocation cannot be resolved soundly.
    fn rebind(&self, m: &ModuleBuf, syms: &SymbolTables<'_>) -> Option<NativeFn> {
        let mut relocs = Vec::with_capacity(self.relocs.len());
        let ro_len = m.rodata.len() as u32;
        let data_len = m.data.len() as u32;
        for rel in &self.relocs {
            let bound = match rel {
                SymbolicReloc::CallFunc { word, sym, is_tail } => {
                    let func = *syms.fn_sym_to_id.get(sym.as_str())?;
                    NativeReloc::CallFunc { word: *word, func, is_tail: *is_tail }
                }
                SymbolicReloc::CallExt { word, sym, is_tail } => {
                    let import = *syms.import_sym_to_id.get(sym.as_str())?;
                    NativeReloc::CallExt { word: *word, import, is_tail: *is_tail }
                }
                SymbolicReloc::FuncAddr { word, sym } => {
                    let func = *syms.fn_sym_to_id.get(sym.as_str())?;
                    NativeReloc::FuncAddr { word: *word, func }
                }
                SymbolicReloc::RodataAddr { word, off } => {
                    if *off > ro_len {
                        return None;
                    }
                    NativeReloc::RodataAddr { word: *word, off: *off }
                }
                SymbolicReloc::DataAddr { word, off } => {
                    if *off > data_len {
                        return None;
                    }
                    NativeReloc::DataAddr { word: *word, off: *off }
                }
                SymbolicReloc::ExtDataGot { word, sym } => {
                    let import = *syms.import_sym_to_id.get(sym.as_str())?;
                    NativeReloc::ExtDataGot { word: *word, import }
                }
                SymbolicReloc::TlsAddr { word, tlv } => NativeReloc::TlsAddr { word: *word, tlv: *tlv },
                SymbolicReloc::JumpTable { word, jmptab } => {
                    if *jmptab > ro_len {
                        return None;
                    }
                    NativeReloc::JumpTable { word: *word, jmptab: *jmptab }
                }
                SymbolicReloc::Arm64TlsLocalExec { word, tlv } => {
                    NativeReloc::Arm64TlsLocalExec { word: *word, tlv: *tlv }
                }
                SymbolicReloc::Arm64TlsDescGot { word, tlv } => {
                    NativeReloc::Arm64TlsDescGot { word: *word, tlv: *tlv }
                }
                SymbolicReloc::X64Rel32Func { off, sym, is_tail } => {
                    let func = *syms.fn_sym_to_id.get(sym.as_str())?;
                    NativeReloc::X64Rel32Func { off: *off, func, is_tail: *is_tail }
                }
                SymbolicReloc::X64GotRel32Ext { off, sym, is_tail } => {
                    let import = *syms.import_sym_to_id.get(sym.as_str())?;
                    NativeReloc::X64GotRel32Ext { off: *off, import, is_tail: *is_tail }
                }
                SymbolicReloc::X64Rel32Rodata { off, ro_off } => {
                    if *ro_off > ro_len {
                        return None;
                    }
                    NativeReloc::X64Rel32Rodata { off: *off, ro_off: *ro_off }
                }
                SymbolicReloc::X64Rel32Data { off, data_off } => {
                    if *data_off > data_len {
                        return None;
                    }
                    NativeReloc::X64Rel32Data { off: *off, data_off: *data_off }
                }
                SymbolicReloc::X64Rel32JumpTable { off, jmptab } => {
                    if *jmptab > ro_len {
                        return None;
                    }
                    NativeReloc::X64Rel32JumpTable { off: *off, jmptab: *jmptab }
                }
                SymbolicReloc::X64TlsLocalExec { off, tlv } => {
                    NativeReloc::X64TlsLocalExec { off: *off, tlv: *tlv }
                }
                SymbolicReloc::X64TlsDescGot { off, tlv } => {
                    NativeReloc::X64TlsDescGot { off: *off, tlv: *tlv }
                }
                SymbolicReloc::X64TlvDesc { off, tlv } => NativeReloc::X64TlvDesc { off: *off, tlv: *tlv },
            };
            relocs.push(bound);
        }
        Some(NativeFn {
            words: self.words.clone(),
            bytes: self.bytes.clone(),
            relocs,
            unwind: self.unwind,
            call_sites: self.call_sites.clone(),
        })
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut p = Vec::with_capacity(128 + self.words.len() * 4 + self.bytes.len() + self.relocs.len() * 24);
        // Summary
        p.extend_from_slice(&self.summary.body_hash);
        p.extend_from_slice(&self.summary.post_opt_hash);
        p.extend_from_slice(&self.summary.inst_count.to_le_bytes());
        p.extend_from_slice(&self.summary.block_count.to_le_bytes());
        p.extend_from_slice(&self.summary.inline_cost.to_le_bytes());
        p.extend_from_slice(&self.summary.flags.to_le_bytes());
        p.extend_from_slice(&self.summary.clobber_mask.to_le_bytes());
        // Unwind
        p.extend_from_slice(&self.unwind.frame_bytes.to_le_bytes());
        p.extend_from_slice(&self.unwind.saved_gpr_mask.to_le_bytes());
        p.push(self.unwind.saved_fpr_mask);
        p.push(u8::from(self.unwind.has_fp_lr) | (u8::from(self.unwind.frameless) << 1));
        // Words & bytes
        p.extend_from_slice(&(self.words.len() as u32).to_le_bytes());
        for &w in &self.words {
            p.extend_from_slice(&w.to_le_bytes());
        }
        p.extend_from_slice(&(self.bytes.len() as u32).to_le_bytes());
        p.extend_from_slice(&self.bytes);
        // Call sites
        p.extend_from_slice(&(self.call_sites.len() as u32).to_le_bytes());
        for cs in &self.call_sites {
            p.extend_from_slice(&cs.call_word.to_le_bytes());
            p.extend_from_slice(&cs.lpad_word.to_le_bytes());
            p.push(u8::from(cs.is_catch));
        }
        // Relocs
        p.extend_from_slice(&(self.relocs.len() as u32).to_le_bytes());
        let put_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        for r in &self.relocs {
            match r {
                SymbolicReloc::CallFunc { word, sym, is_tail } => {
                    p.push(1);
                    p.extend_from_slice(&word.to_le_bytes());
                    p.push(u8::from(*is_tail));
                    put_str(&mut p, sym);
                }
                SymbolicReloc::CallExt { word, sym, is_tail } => {
                    p.push(2);
                    p.extend_from_slice(&word.to_le_bytes());
                    p.push(u8::from(*is_tail));
                    put_str(&mut p, sym);
                }
                SymbolicReloc::FuncAddr { word, sym } => {
                    p.push(3);
                    p.extend_from_slice(&word.to_le_bytes());
                    put_str(&mut p, sym);
                }
                SymbolicReloc::RodataAddr { word, off } => {
                    p.push(4);
                    p.extend_from_slice(&word.to_le_bytes());
                    p.extend_from_slice(&off.to_le_bytes());
                }
                SymbolicReloc::DataAddr { word, off } => {
                    p.push(5);
                    p.extend_from_slice(&word.to_le_bytes());
                    p.extend_from_slice(&off.to_le_bytes());
                }
                SymbolicReloc::ExtDataGot { word, sym } => {
                    p.push(6);
                    p.extend_from_slice(&word.to_le_bytes());
                    put_str(&mut p, sym);
                }
                SymbolicReloc::TlsAddr { word, tlv } => {
                    p.push(7);
                    p.extend_from_slice(&word.to_le_bytes());
                    p.extend_from_slice(&tlv.to_le_bytes());
                }
                SymbolicReloc::JumpTable { word, jmptab } => {
                    p.push(8);
                    p.extend_from_slice(&word.to_le_bytes());
                    p.extend_from_slice(&jmptab.to_le_bytes());
                }
                SymbolicReloc::Arm64TlsLocalExec { word, tlv } => {
                    p.push(9);
                    p.extend_from_slice(&word.to_le_bytes());
                    p.extend_from_slice(&tlv.to_le_bytes());
                }
                SymbolicReloc::Arm64TlsDescGot { word, tlv } => {
                    p.push(10);
                    p.extend_from_slice(&word.to_le_bytes());
                    p.extend_from_slice(&tlv.to_le_bytes());
                }
                SymbolicReloc::X64Rel32Func { off, sym, is_tail } => {
                    p.push(11);
                    p.extend_from_slice(&off.to_le_bytes());
                    p.push(u8::from(*is_tail));
                    put_str(&mut p, sym);
                }
                SymbolicReloc::X64GotRel32Ext { off, sym, is_tail } => {
                    p.push(12);
                    p.extend_from_slice(&off.to_le_bytes());
                    p.push(u8::from(*is_tail));
                    put_str(&mut p, sym);
                }
                SymbolicReloc::X64Rel32Rodata { off, ro_off } => {
                    p.push(13);
                    p.extend_from_slice(&off.to_le_bytes());
                    p.extend_from_slice(&ro_off.to_le_bytes());
                }
                SymbolicReloc::X64Rel32Data { off, data_off } => {
                    p.push(14);
                    p.extend_from_slice(&off.to_le_bytes());
                    p.extend_from_slice(&data_off.to_le_bytes());
                }
                SymbolicReloc::X64Rel32JumpTable { off, jmptab } => {
                    p.push(15);
                    p.extend_from_slice(&off.to_le_bytes());
                    p.extend_from_slice(&jmptab.to_le_bytes());
                }
                SymbolicReloc::X64TlsLocalExec { off, tlv } => {
                    p.push(16);
                    p.extend_from_slice(&off.to_le_bytes());
                    p.extend_from_slice(&tlv.to_le_bytes());
                }
                SymbolicReloc::X64TlsDescGot { off, tlv } => {
                    p.push(17);
                    p.extend_from_slice(&off.to_le_bytes());
                    p.extend_from_slice(&tlv.to_le_bytes());
                }
                SymbolicReloc::X64TlvDesc { off, tlv } => {
                    p.push(18);
                    p.extend_from_slice(&off.to_le_bytes());
                    p.extend_from_slice(&tlv.to_le_bytes());
                }
            }
        }
        p
    }

    pub fn decode(p: &[u8]) -> Option<Self> {
        let mut pos = 0usize;
        let take = |pos: &mut usize, n: usize| -> Option<&[u8]> {
            let end = pos.checked_add(n)?;
            let slice = p.get(*pos..end)?;
            *pos = end;
            Some(slice)
        };
        let rd_u8 = |pos: &mut usize| -> Option<u8> { take(pos, 1).map(|b| b[0]) };
        let rd_u16 = |pos: &mut usize| -> Option<u16> {
            take(pos, 2).map(|b| u16::from_le_bytes(b.try_into().unwrap()))
        };
        let rd_u32 = |pos: &mut usize| -> Option<u32> {
            take(pos, 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        };
        let rd_u64 = |pos: &mut usize| -> Option<u64> {
            take(pos, 8).map(|b| u64::from_le_bytes(b.try_into().unwrap()))
        };
        let rd_32 = |pos: &mut usize| -> Option<[u8; 32]> {
            take(pos, 32).map(|b| b.try_into().unwrap())
        };
        let rd_str = |pos: &mut usize| -> Option<String> {
            let len = rd_u32(pos)? as usize;
            let bytes = take(pos, len)?;
            std::str::from_utf8(bytes).ok().map(str::to_string)
        };

        let summary = FnOptSummary {
            body_hash: rd_32(&mut pos)?,
            post_opt_hash: rd_32(&mut pos)?,
            inst_count: rd_u32(&mut pos)?,
            block_count: rd_u32(&mut pos)?,
            inline_cost: rd_u32(&mut pos)?,
            flags: rd_u16(&mut pos)?,
            clobber_mask: rd_u64(&mut pos)?,
        };
        let frame_bytes = rd_u32(&mut pos)?;
        let saved_gpr_mask = rd_u16(&mut pos)?;
        let saved_fpr_mask = rd_u8(&mut pos)?;
        let uflags = rd_u8(&mut pos)?;
        let unwind = NativeUnwind {
            frame_bytes,
            saved_gpr_mask,
            saved_fpr_mask,
            has_fp_lr: (uflags & 1) != 0,
            frameless: (uflags & 2) != 0,
        };

        let n_words = rd_u32(&mut pos)? as usize;
        let word_bytes = take(&mut pos, n_words.checked_mul(4)?)?;
        let mut words = Vec::with_capacity(n_words);
        for c in word_bytes.chunks_exact(4) {
            words.push(u32::from_le_bytes(c.try_into().unwrap()));
        }
        let n_bytes = rd_u32(&mut pos)? as usize;
        let bytes = take(&mut pos, n_bytes)?.to_vec();

        let n_cs = rd_u32(&mut pos)? as usize;
        let mut call_sites = Vec::with_capacity(n_cs);
        for _ in 0..n_cs {
            call_sites.push(NativeCallSite {
                call_word: rd_u32(&mut pos)?,
                lpad_word: rd_u32(&mut pos)?,
                is_catch: rd_u8(&mut pos)? != 0,
            });
        }

        let n_rel = rd_u32(&mut pos)? as usize;
        let mut relocs = Vec::with_capacity(n_rel);
        for _ in 0..n_rel {
            let tag = rd_u8(&mut pos)?;
            let r = match tag {
                1 => SymbolicReloc::CallFunc {
                    word: rd_u32(&mut pos)?,
                    is_tail: rd_u8(&mut pos)? != 0,
                    sym: rd_str(&mut pos)?,
                },
                2 => SymbolicReloc::CallExt {
                    word: rd_u32(&mut pos)?,
                    is_tail: rd_u8(&mut pos)? != 0,
                    sym: rd_str(&mut pos)?,
                },
                3 => SymbolicReloc::FuncAddr { word: rd_u32(&mut pos)?, sym: rd_str(&mut pos)? },
                4 => SymbolicReloc::RodataAddr { word: rd_u32(&mut pos)?, off: rd_u32(&mut pos)? },
                5 => SymbolicReloc::DataAddr { word: rd_u32(&mut pos)?, off: rd_u32(&mut pos)? },
                6 => SymbolicReloc::ExtDataGot { word: rd_u32(&mut pos)?, sym: rd_str(&mut pos)? },
                7 => SymbolicReloc::TlsAddr { word: rd_u32(&mut pos)?, tlv: rd_u32(&mut pos)? },
                8 => SymbolicReloc::JumpTable { word: rd_u32(&mut pos)?, jmptab: rd_u32(&mut pos)? },
                9 => SymbolicReloc::Arm64TlsLocalExec { word: rd_u32(&mut pos)?, tlv: rd_u32(&mut pos)? },
                10 => SymbolicReloc::Arm64TlsDescGot { word: rd_u32(&mut pos)?, tlv: rd_u32(&mut pos)? },
                11 => SymbolicReloc::X64Rel32Func {
                    off: rd_u32(&mut pos)?,
                    is_tail: rd_u8(&mut pos)? != 0,
                    sym: rd_str(&mut pos)?,
                },
                12 => SymbolicReloc::X64GotRel32Ext {
                    off: rd_u32(&mut pos)?,
                    is_tail: rd_u8(&mut pos)? != 0,
                    sym: rd_str(&mut pos)?,
                },
                13 => SymbolicReloc::X64Rel32Rodata { off: rd_u32(&mut pos)?, ro_off: rd_u32(&mut pos)? },
                14 => SymbolicReloc::X64Rel32Data { off: rd_u32(&mut pos)?, data_off: rd_u32(&mut pos)? },
                15 => SymbolicReloc::X64Rel32JumpTable { off: rd_u32(&mut pos)?, jmptab: rd_u32(&mut pos)? },
                16 => SymbolicReloc::X64TlsLocalExec { off: rd_u32(&mut pos)?, tlv: rd_u32(&mut pos)? },
                17 => SymbolicReloc::X64TlsDescGot { off: rd_u32(&mut pos)?, tlv: rd_u32(&mut pos)? },
                18 => SymbolicReloc::X64TlvDesc { off: rd_u32(&mut pos)?, tlv: rd_u32(&mut pos)? },
                _ => return None,
            };
            relocs.push(r);
        }
        if pos != p.len() {
            return None;
        }
        Some(Self { words, bytes, relocs, unwind, call_sites, summary })
    }
}

// ---------------------------------------------------------------------------
// Stateless Batched `.ccoptpack` Store (`.concorde-inc-opt/pack.ccoptpack`)
// ---------------------------------------------------------------------------

/// Zero-copy `mmap`-backed view over a verified `.ccoptpack` file.
/// Supports O(log N) binary-search lookups directly over the OS page-cache mapping with 0 heap allocations.
pub struct LoadedPack {
    mapped: MappedFile,
    n_entries: usize,
    index_off: usize,
}

impl LoadedPack {
    #[inline]
    fn entry_meta(&self, idx: usize) -> ([u8; 32], usize, usize) {
        let base = self.index_off + idx * PACK_INDEX_ENTRY_LEN;
        let bytes = self.mapped.as_slice();
        let key: [u8; 32] = bytes[base..base + 32].try_into().unwrap();
        let off = u32::from_le_bytes(bytes[base + 32..base + 36].try_into().unwrap()) as usize;
        let len = u32::from_le_bytes(bytes[base + 36..base + 40].try_into().unwrap()) as usize;
        (key, off, len)
    }

    #[inline]
    fn raw_slice(&self, off: usize, len: usize) -> Option<&[u8]> {
        let end = off.checked_add(len)?;
        if off < PACK_HEADER_LEN || end > self.index_off {
            return None;
        }
        self.mapped.as_slice().get(off..end)
    }

    /// Binary-searches the sorted index in `mmap` and decodes the matching [`CachedNativeFn`].
    pub fn get(&self, key: FnOptKey) -> Option<CachedNativeFn> {
        let mut lo = 0usize;
        let mut hi = self.n_entries;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let (k, off, len) = self.entry_meta(mid);
            match k.cmp(&key.0) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => return CachedNativeFn::decode(self.raw_slice(off, len)?),
            }
        }
        None
    }
}

/// Stateless disk-backed batched cache of per-function optimized machine code (`.concorde-inc-opt/pack.ccoptpack`).
/// Replaces hundreds of per-function files + `rename(2)`s with ONE zero-copy `mmap` read and ONE atomic write.
#[derive(Clone, Debug)]
pub struct IncOptStore {
    root: PathBuf,
}

impl IncOptStore {
    pub fn at(root: PathBuf) -> Self {
        Self { root }
    }

    pub fn default_for_output(out_path: &str, out_dir: Option<&str>) -> PathBuf {
        if let Some(d) = out_dir.filter(|s| !s.is_empty()) {
            return Path::new(d).join(".concorde-inc-opt");
        }
        if !out_path.is_empty()
            && let Some(p) = Path::new(out_path).parent()
            && !p.as_os_str().is_empty()
        {
            return p.join(".concorde-inc-opt");
        }
        PathBuf::from(".concorde-inc-opt")
    }

    pub fn pack_path(&self) -> PathBuf {
        self.root.join("pack.ccoptpack")
    }

    /// Memory-maps and hardware-CRC32C verifies `pack.ccoptpack`. Auto-evicts corrupt files and returns `None`.
    pub fn load_pack(&self) -> Option<LoadedPack> {
        let path = self.pack_path();
        if !path.is_file() {
            return None;
        }
        let Ok(mapped) = MappedFile::open(&path) else {
            return None;
        };
        let bytes = mapped.as_slice();
        let valid = (|| -> Option<(usize, usize)> {
            if bytes.len() < PACK_HEADER_LEN || &bytes[..8] != PACK_MAGIC {
                return None;
            }
            let n_entries = u32::from_le_bytes(bytes[8..12].try_into().ok()?) as usize;
            let index_off = u32::from_le_bytes(bytes[12..16].try_into().ok()?) as usize;
            let expected_crc = u32::from_le_bytes(bytes[20..24].try_into().ok()?);
            let expected_end = index_off.checked_add(n_entries.checked_mul(PACK_INDEX_ENTRY_LEN)?)?;
            if index_off < PACK_HEADER_LEN || expected_end != bytes.len() {
                return None;
            }
            if crc32c(&bytes[PACK_HEADER_LEN..]) != expected_crc {
                return None;
            }
            Some((n_entries, index_off))
        })();
        match valid {
            Some((n_entries, index_off)) => Some(LoadedPack { mapped, n_entries, index_off }),
            None => {
                drop(mapped);
                let _ = std::fs::remove_file(&path);
                None
            }
        }
    }

    /// Atomically merges `new_entries` with `existing` (copying unchanged payloads straight from `mmap` with
    /// zero decode/re-encode!) and writes ONE single `pack.ccoptpack` via temp file + `rename(2)`.
    pub fn save_pack_merged(
        &self,
        existing: Option<&LoadedPack>,
        new_entries: &[(FnOptKey, Vec<u8>)],
    ) -> Result<PathBuf, String> {
        let dest = self.pack_path();
        if new_entries.is_empty() {
            return Ok(dest);
        }
        let mut sorted_new: Vec<([u8; 32], &[u8])> =
            new_entries.iter().map(|(k, b)| (k.0, b.as_slice())).collect();
        sorted_new.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        sorted_new.dedup_by(|a, b| a.0 == b.0);

        let existing_n = existing.map_or(0, |p| p.n_entries);
        let cap = (existing_n + sorted_new.len()).min(PACK_MAX_ENTRIES);
        let mut merged: Vec<([u8; 32], &[u8])> = Vec::with_capacity(cap);
        let mut ei = 0usize;
        let mut ni = 0usize;
        while ei < existing_n && ni < sorted_new.len() {
            let (ek, eoff, elen) = existing.unwrap().entry_meta(ei);
            let (nk, nbytes) = sorted_new[ni];
            match ek.cmp(&nk) {
                std::cmp::Ordering::Less => {
                    if let Some(s) = existing.unwrap().raw_slice(eoff, elen) {
                        merged.push((ek, s));
                    }
                    ei += 1;
                }
                std::cmp::Ordering::Greater => {
                    merged.push((nk, nbytes));
                    ni += 1;
                }
                std::cmp::Ordering::Equal => {
                    merged.push((nk, nbytes));
                    ei += 1;
                    ni += 1;
                }
            }
        }
        while ei < existing_n {
            let (ek, eoff, elen) = existing.unwrap().entry_meta(ei);
            if let Some(s) = existing.unwrap().raw_slice(eoff, elen) {
                merged.push((ek, s));
            }
            ei += 1;
        }
        while ni < sorted_new.len() {
            merged.push(sorted_new[ni]);
            ni += 1;
        }
        if merged.len() > PACK_MAX_ENTRIES {
            merged.truncate(PACK_MAX_ENTRIES);
        }

        let payload_bytes: usize = merged.iter().map(|(_, s)| s.len()).sum();
        let index_off = PACK_HEADER_LEN + payload_bytes;
        let total_len = index_off + merged.len() * PACK_INDEX_ENTRY_LEN;
        if u32::try_from(total_len).is_err() {
            return Err("ccoptpack exceeded 4 GiB limit".into());
        }
        let mut buf = Vec::with_capacity(total_len);
        buf.extend_from_slice(PACK_MAGIC);
        buf.extend_from_slice(&(merged.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(index_off as u32).to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // crc32c placeholder

        let mut offsets: Vec<(u32, u32)> = Vec::with_capacity(merged.len());
        for &(_, slice) in &merged {
            let off = buf.len() as u32;
            buf.extend_from_slice(slice);
            offsets.push((off, slice.len() as u32));
        }
        for ((key, _), (off, len)) in merged.iter().zip(offsets) {
            buf.extend_from_slice(key);
            buf.extend_from_slice(&off.to_le_bytes());
            buf.extend_from_slice(&len.to_le_bytes());
        }
        let checksum = crc32c(&buf[PACK_HEADER_LEN..]);
        buf[20..24].copy_from_slice(&checksum.to_le_bytes());
        write_file_atomic(&dest, &buf)?;
        Ok(dest)
    }
}

// ---------------------------------------------------------------------------
// Selective Bottom-Up SCC Incremental Optimizer Driver
// ---------------------------------------------------------------------------

/// Summary report returned by [`optimize_incremental_sccs`].
#[derive(Clone, Debug, Default)]
pub struct IncOptReport {
    pub total_fns: usize,
    pub lifted_fns: usize,
    pub scc_total: usize,
    pub scc_hits: usize,
    pub scc_misses: usize,
    pub fn_hits: usize,
    pub fn_misses: usize,
    pub native_fns: usize,
    pub opt_ms: f64,
}

impl IncOptReport {
    pub fn skip_rate(&self) -> f64 {
        let total = self.fn_hits + self.fn_misses;
        if total == 0 { 0.0 } else { (self.fn_hits as f64) / (total as f64) }
    }
}

fn compute_scc_keys(
    scc: &[usize],
    syms: &SymbolTables<'_>,
    opt_cfg_hash: &[u8; 32],
    abi_pin_hash: &[u8; 32],
    body_hashes: &[Option<FnBodyHash>],
    cg: &CallGraph,
    summaries: &[Option<FnOptSummary>],
) -> Option<Vec<(usize, FnOptKey)>> {
    let mut members: Vec<(usize, &str, FnBodyHash)> = Vec::with_capacity(scc.len());
    for &fid in scc {
        let sym = syms.unique_fn_name(fid as u32)?;
        let bh = body_hashes[fid]?;
        members.push((fid, sym, bh));
    }
    members.sort_unstable_by(|a, b| a.1.cmp(b.1).then_with(|| a.0.cmp(&b.0)));

    let mut ext_callees: Vec<(&str, [u8; 32])> = Vec::new();
    for &(fid, _, _) in &members {
        for &cid in &cg.callees[fid] {
            if scc.contains(&cid) {
                continue;
            }
            let csym = syms.unique_fn_name(cid as u32)?;
            let digest = match summaries[cid] {
                Some(sum) => sum.digest(),
                None => body_hashes[cid].map_or([0u8; 32], |b| b.0),
            };
            ext_callees.push((csym, digest));
        }
    }
    ext_callees.sort_unstable_by(|a, b| a.0.cmp(b.0).then_with(|| a.1.cmp(&b.1)));
    ext_callees.dedup();

    let mut h = Blake3Hasher::new();
    h.update(b"concorde-inc-opt-scc-v1");
    h.update_u32(INC_OPT_ABI_VERSION);
    h.update(opt_cfg_hash);
    h.update(abi_pin_hash);
    h.update_u32(members.len() as u32);
    for &(_, sym, bh) in &members {
        h.update_len_bytes(sym.as_bytes());
        h.update(&bh.0);
    }
    h.update_u32(ext_callees.len() as u32);
    for &(csym, digest) in &ext_callees {
        h.update_len_bytes(csym.as_bytes());
        h.update(&digest);
    }
    let scc_digest = h.finalize();

    let mut out = Vec::with_capacity(members.len());
    for (fid, sym, _) in members {
        let mut kh = Blake3Hasher::new();
        kh.update(b"concorde-inc-opt-fn-v1");
        kh.update(&scc_digest);
        kh.update_len_bytes(sym.as_bytes());
        out.push((fid, FnOptKey(kh.finalize())));
    }
    Some(out)
}

fn pre_clean_fn(
    f: &mut SsaFn,
    cfg: &OptConfig,
    mem_ids: concorde_opt::mem_opt::MemImportIds,
    rodata_opt: Option<&[u8]>,
) {
    concorde_opt::mem2reg::run(f);
    if cfg.opt_mode >= 1 {
        concorde_opt::mem_opt::lower_mem_intrinsics(f, mem_ids, cfg.opt_mode);
    }
    let rounds = if cfg.opt_mode <= 1 { 1 } else { 2 };
    for _ in 0..rounds {
        if concorde_opt::sroa::run(f) == 0 {
            break;
        }
        if concorde_opt::mem2reg::run(f) == 0 {
            break;
        }
    }
    concorde_opt::sccp::run_with_module_data(f, None, rodata_opt);
    concorde_opt::gvn::run(f, cfg.opt_mode);
}

fn post_mid_opt_fn(f: &mut SsaFn, cfg: &OptConfig, rodata_opt: Option<&[u8]>) {
    if cfg.opt_mode >= 2 {
        concorde_opt::mem_opt::run(f);
        concorde_opt::sccp::run_with_module_data(f, None, rodata_opt);
        concorde_opt::gvn::run(f, cfg.opt_mode);
        let ls = concorde_opt::loop_opt::run(f, cfg);
        let fin = concorde_opt::loop_opt::finish(f, cfg);
        if ls.changed || fin {
            concorde_opt::sccp::run_with_module_data(f, None, rodata_opt);
            concorde_opt::gvn::run(f, cfg.opt_mode);
        }
    }
    concorde_opt::layout::order_blocks(f);
}

fn compile_native_fn(f: &SsaFn, cfg: &OptConfig) -> Option<NativeFn> {
    match cfg.target {
        OptTarget::Arm64Macos => {
            concorde_opt::emit_a64::compile_fn_for_target(f, concorde_opt::emit_a64::A64Target::Macos)
        }
        OptTarget::Arm64Linux => {
            let t = if cfg.elf_lib {
                concorde_opt::emit_a64::A64Target::LinuxLib
            } else {
                concorde_opt::emit_a64::A64Target::Linux
            };
            concorde_opt::emit_a64::compile_fn_for_target(f, t)
        }
        OptTarget::X86_64Linux | OptTarget::X86_64Macos => {
            let macos = cfg.target == OptTarget::X86_64Macos;
            let t = concorde_opt::x64::X64Target {
                macos,
                lib: cfg.elf_lib && !macos,
                features: cfg.x64_features,
            };
            concorde_opt::x64::compile_fn(f, &t)
        }
    }
}

/// Groups bottom-up Tarjan SCCs into parallel topological waves: every SCC in wave `w` depends
/// strictly on SCCs in waves `< w`, so all dirty SCCs in the same wave compile in parallel safely.
fn compute_scc_waves(sccs: &[Vec<usize>], cg: &CallGraph, n_funcs: usize) -> Vec<Vec<usize>> {
    let mut fn_to_scc = vec![usize::MAX; n_funcs];
    for (si, scc) in sccs.iter().enumerate() {
        for &fid in scc {
            if fid < n_funcs {
                fn_to_scc[fid] = si;
            }
        }
    }
    let mut scc_wave = vec![0usize; sccs.len()];
    let mut max_wave = 0usize;
    for (si, scc) in sccs.iter().enumerate() {
        let mut w = 0usize;
        for &fid in scc {
            for &cid in &cg.callees[fid] {
                let csi = fn_to_scc[cid];
                if csi != si && csi < sccs.len() {
                    w = w.max(scc_wave[csi] + 1);
                }
            }
        }
        scc_wave[si] = w;
        max_wave = max_wave.max(w);
    }
    let mut waves: Vec<Vec<usize>> = vec![Vec::new(); max_wave + 1];
    for (si, &w) in scc_wave.iter().enumerate() {
        waves[w].push(si);
    }
    waves
}

struct CompiledMember {
    fid: usize,
    summary: FnOptSummary,
    native: Option<NativeFn>,
    encoded: Option<(FnOptKey, Vec<u8>)>,
}

#[allow(clippy::too_many_arguments)]
fn compile_dirty_scc(
    live_members: &[usize],
    member_keys: Option<&[(usize, FnOptKey)]>,
    lifted: &[Option<SsaFn>],
    body_hashes: &[Option<FnBodyHash>],
    cg: &CallGraph,
    m: &ModuleBuf,
    syms: &SymbolTables<'_>,
    sec_hashes: &ModuleSectionHashes,
    cfg: &OptConfig,
    mem_ids: concorde_opt::mem_opt::MemImportIds,
    rodata_opt: Option<&[u8]>,
    inline_scratch: &mut Vec<Option<SsaFn>>,
) -> Vec<CompiledMember> {
    let mut scc_fns: Vec<(usize, SsaFn)> = Vec::with_capacity(live_members.len());
    for &fid in live_members {
        if let Some(mut f) = lifted[fid].clone() {
            pre_clean_fn(&mut f, cfg, mem_ids, rodata_opt);
            scc_fns.push((fid, f));
        }
    }

    if cfg.fat_lto_inline {
        let mut small_callees: Vec<usize> = Vec::new();
        for &(fid, _) in &scc_fns {
            for &cid in &cg.callees[fid] {
                if !live_members.contains(&cid)
                    && !small_callees.contains(&cid)
                    && let Some(cf) = lifted[cid].as_ref()
                    && !cf.is_cold
                    && cf.blocks.iter().map(|b| b.insts.len()).sum::<usize>() <= 96
                {
                    small_callees.push(cid);
                }
            }
        }
        if !small_callees.is_empty() || scc_fns.len() > 1 {
            if inline_scratch.len() < m.n_funcs {
                inline_scratch.resize_with(m.n_funcs, || None);
            }
            let mut placed = Vec::with_capacity(scc_fns.len() + small_callees.len());
            for (fid, f) in scc_fns.drain(..) {
                inline_scratch[fid] = Some(f);
                placed.push(fid);
            }
            for &cid in &small_callees {
                if let Some(mut cf) = lifted[cid].clone() {
                    pre_clean_fn(&mut cf, cfg, mem_ids, rodata_opt);
                    inline_scratch[cid] = Some(cf);
                    placed.push(cid);
                }
            }
            concorde_opt::inline::run(inline_scratch, m, cfg);
            for &fid in live_members {
                if let Some(f) = inline_scratch[fid].take() {
                    scc_fns.push((fid, f));
                }
            }
            for fid in placed {
                inline_scratch[fid] = None;
            }
        }
    }

    let key_map: FxMap<usize, FnOptKey> = member_keys
        .into_iter()
        .flatten()
        .copied()
        .collect();

    let workers = concorde_cpu::Capabilities::global().cpu_threads.clamp(1, 16);
    if scc_fns.len() >= 8 && workers > 1 {
        let n_m = scc_fns.len();
        let n_w = workers.min(n_m);
        let slots: Vec<std::sync::OnceLock<CompiledMember>> =
            (0..n_m).map(|_| std::sync::OnceLock::new()).collect();
        let slots_ref = &slots;
        let key_map_ref = &key_map;
        let mut scc_opts: Vec<Option<(usize, SsaFn)>> = scc_fns.into_iter().map(Some).collect();
        let chunk_sz = n_m.div_ceil(n_w);
        std::thread::scope(|s| {
            for (ci, chunk) in scc_opts.chunks_mut(chunk_sz).enumerate() {
                let base = ci * chunk_sz;
                s.spawn(move || {
                    for (off, item) in chunk.iter_mut().enumerate() {
                        let Some((fid, mut f)) = item.take() else {
                            continue;
                        };
                        post_mid_opt_fn(&mut f, cfg, rodata_opt);
                        let post_hash = hash_ssa_fn_with_syms(&f, syms, sec_hashes);
                        let bh = body_hashes[fid].unwrap_or_default();
                        let compiled = compile_native_fn(&f, cfg);
                        let unwind = compiled.as_ref().map(|nf| nf.unwind);
                        let summary = summarize_ssa_fn(&f, bh, post_hash, unwind);
                        let encoded = compiled.as_ref().and_then(|nf| {
                            let key = *key_map_ref.get(&fid)?;
                            let cached = CachedNativeFn::from_native(nf, summary, syms)?;
                            Some((key, cached.encode()))
                        });
                        let _ = slots_ref[base + off].set(CompiledMember {
                            fid,
                            summary,
                            native: compiled,
                            encoded,
                        });
                    }
                });
            }
        });
        return slots.into_iter().map(|s| s.into_inner().unwrap()).collect();
    }

    let mut out = Vec::with_capacity(scc_fns.len());
    for (fid, mut f) in scc_fns {
        post_mid_opt_fn(&mut f, cfg, rodata_opt);
        let post_hash = hash_ssa_fn_with_syms(&f, syms, sec_hashes);
        let bh = body_hashes[fid].unwrap_or_default();
        let compiled = compile_native_fn(&f, cfg);
        let unwind = compiled.as_ref().map(|nf| nf.unwind);
        let summary = summarize_ssa_fn(&f, bh, post_hash, unwind);
        let encoded = compiled.as_ref().and_then(|nf| {
            let key = *key_map.get(&fid)?;
            let cached = CachedNativeFn::from_native(nf, summary, syms)?;
            Some((key, cached.encode()))
        });
        out.push(CompiledMember { fid, summary, native: compiled, encoded });
    }
    out
}

/// Runs stateless bottom-up SCC incremental optimization on `m`, skipping `inline` + `mid` + `back`
/// for every unchanged SCC whose cached [`CachedNativeFn`] rebinds cleanly against `m`.
/// Parallelizes lifting, hashing, and independent topological SCC waves across `shared_pool()`,
/// persisting all newly compiled functions in ONE atomic `.ccoptpack` write.
pub fn optimize_incremental_sccs(
    m: &mut ModuleBuf,
    cfg: OptConfig,
    store: &IncOptStore,
) -> IncOptReport {
    optimize_incremental_sccs_with_compiler_id(m, cfg, store, crate::inc::compiler_exe_id())
}

/// Same as [`optimize_incremental_sccs`] with an explicit `compiler_id` (used for deterministic
/// ABI-pin invalidation tests).
pub fn optimize_incremental_sccs_with_compiler_id(
    m: &mut ModuleBuf,
    cfg: OptConfig,
    store: &IncOptStore,
    compiler_id: u64,
) -> IncOptReport {
    let t0 = Instant::now();
    let n_funcs = m.n_funcs;
    if cfg.opt_mode == 0 || n_funcs == 0 {
        return IncOptReport { total_fns: n_funcs, ..Default::default() };
    }

    let workers = concorde_cpu::Capabilities::global().cpu_threads.clamp(1, 16);
    let pool = concorde_cpu::shared_pool();

    // 1. Lift all functions from `ModuleBuf` in parallel.
    let lift_view = concorde_opt::lift::LiftView::from_module(m);
    let mut lifted: Vec<Option<SsaFn>> = if n_funcs < 16 || workers <= 1 {
        (0..n_funcs)
            .map(|fid| concorde_opt::lift::lift_fn_from_view(&lift_view, fid as u32))
            .collect()
    } else {
        const CHUNK: usize = 16;
        let slots: Vec<std::sync::OnceLock<Option<SsaFn>>> =
            (0..n_funcs).map(|_| std::sync::OnceLock::new()).collect();
        let n_chunks = n_funcs.div_ceil(CHUNK);
        let lv = &lift_view;
        pool.for_each_claimed(n_chunks, workers, |ci| {
            let lo = ci * CHUNK;
            let hi = (lo + CHUNK).min(n_funcs);
            for fid in lo..hi {
                let _ = slots[fid].set(concorde_opt::lift::lift_fn_from_view(lv, fid as u32));
            }
        });
        slots.into_iter().map(|s| s.into_inner().unwrap()).collect()
    };
    let fn_ranges = lift_view.fn_ranges;
    concorde_opt::inline::mark_cold_fns(&mut lifted, m);

    let lifted_fns = lifted.iter().filter(|f| f.is_some()).count();
    let syms = SymbolTables::build(m);
    let sec_hashes = ModuleSectionHashes::from_module(m);
    let opt_cfg_hash = hash_opt_config(&cfg);
    let abi_pin_hash = global_abi_pin_hash(m, &cfg, compiler_id);
    let mem_ids = concorde_opt::mem_opt::MemImportIds::from_module(m);
    let rodata_opt = (!m.rodata.is_empty()).then_some(m.rodata.as_slice());

    // 2. Build direct call graph + bottom-up Tarjan SCC waves + parallel canonical body hashes.
    let cg = CallGraph::from_ssa_fns(&lifted);
    let sccs = cg.compute_sccs();
    let waves = compute_scc_waves(&sccs, &cg, n_funcs);
    let body_hashes: Vec<Option<FnBodyHash>> = if n_funcs < 16 || workers <= 1 {
        lifted
            .iter()
            .map(|opt_f| opt_f.as_ref().map(|f| hash_ssa_fn_with_syms(f, &syms, &sec_hashes)))
            .collect()
    } else {
        const CHUNK: usize = 16;
        let slots: Vec<std::sync::OnceLock<Option<FnBodyHash>>> =
            (0..n_funcs).map(|_| std::sync::OnceLock::new()).collect();
        let n_chunks = n_funcs.div_ceil(CHUNK);
        let lifted_ref = &lifted;
        let syms_ref = &syms;
        let sec_ref = &sec_hashes;
        pool.for_each_claimed(n_chunks, workers, |ci| {
            let lo = ci * CHUNK;
            let hi = (lo + CHUNK).min(n_funcs);
            for fid in lo..hi {
                let h = lifted_ref[fid]
                    .as_ref()
                    .map(|f| hash_ssa_fn_with_syms(f, syms_ref, sec_ref));
                let _ = slots[fid].set(h);
            }
        });
        slots.into_iter().map(|s| s.into_inner().unwrap()).collect()
    };

    // 3. Zero-copy mmap open of batched `pack.ccoptpack` (single syscall + hardware CRC32C).
    let loaded_pack = store.load_pack();

    // 4. Walk topological SCC waves strictly bottom-up; compile all dirty SCCs in each wave in parallel!
    let mut native: Vec<Option<NativeFn>> = vec![None; n_funcs];
    let mut summaries: Vec<Option<FnOptSummary>> = vec![None; n_funcs];
    let mut new_entries: Vec<(FnOptKey, Vec<u8>)> = Vec::new();
    let mut report = IncOptReport { total_fns: n_funcs, lifted_fns, ..Default::default() };

    for wave in &waves {
        let mut dirty_jobs: Vec<(Vec<usize>, Option<Vec<(usize, FnOptKey)>>)> = Vec::new();
        for &si in wave {
            let live_members: Vec<usize> = sccs[si].iter().copied().filter(|&fid| lifted[fid].is_some()).collect();
            if live_members.is_empty() {
                continue;
            }
            report.scc_total += 1;

            let keys_opt = compute_scc_keys(
                &live_members,
                &syms,
                &opt_cfg_hash,
                &abi_pin_hash,
                &body_hashes,
                &cg,
                &summaries,
            );

            // Fast O(log N) binary-search probe into `mmap`-ed `pack.ccoptpack`.
            if let (Some(pack), Some(member_keys)) = (loaded_pack.as_ref(), keys_opt.as_ref()) {
                let mut rebound: Vec<(usize, NativeFn, FnOptSummary)> = Vec::with_capacity(member_keys.len());
                let mut all_hit = true;
                for &(fid, key) in member_keys {
                    if let Some(cached) = pack.get(key)
                        && let Some(nf) = cached.rebind(m, &syms)
                    {
                        rebound.push((fid, nf, cached.summary));
                    } else {
                        all_hit = false;
                        break;
                    }
                }
                if all_hit {
                    report.scc_hits += 1;
                    report.fn_hits += rebound.len();
                    for (fid, nf, sum) in rebound {
                        summaries[fid] = Some(sum);
                        native[fid] = Some(nf);
                    }
                    continue;
                }
            }

            report.scc_misses += 1;
            report.fn_misses += live_members.len();
            dirty_jobs.push((live_members, keys_opt));
        }

        if dirty_jobs.is_empty() {
            continue;
        }

        let wave_results: Vec<Vec<CompiledMember>> = if dirty_jobs.len() == 1 || workers <= 1 {
            let mut scratch = Vec::new();
            dirty_jobs
                .iter()
                .map(|(members, keys)| {
                    compile_dirty_scc(
                        members,
                        keys.as_deref(),
                        &lifted,
                        &body_hashes,
                        &cg,
                        m,
                        &syms,
                        &sec_hashes,
                        &cfg,
                        mem_ids,
                        rodata_opt,
                        &mut scratch,
                    )
                })
                .collect()
        } else {
            #[derive(Clone, Copy)]
            struct SyncModRef(*const ModuleBuf);
            impl SyncModRef {
                unsafe fn get(self) -> &'static ModuleBuf {
                    // SAFETY: caller ensures `self.0` outlives the returned reference and is read-only.
                    unsafe { &*self.0 }
                }
            }
            // SAFETY: `compile_dirty_scc` -> `concorde_opt::inline::run` only performs immutable CPU reads of
            // `ModuleBuf` slices (`names`, `exports`, `no_inline`, `n_funcs`) while `m` is borrowed immutably.
            unsafe impl Sync for SyncModRef {}
            unsafe impl Send for SyncModRef {}

            let n_jobs = dirty_jobs.len();
            let n_w = workers.min(n_jobs);
            let slots: Vec<std::sync::OnceLock<Vec<CompiledMember>>> =
                (0..n_jobs).map(|_| std::sync::OnceLock::new()).collect();
            let jobs_ref = &dirty_jobs;
            let lifted_ref = &lifted;
            let bh_ref = &body_hashes;
            let cg_ref = &cg;
            let m_ptr = SyncModRef(&*m as *const ModuleBuf);
            let syms_ref = &syms;
            let sec_ref = &sec_hashes;
            let cfg_ref = &cfg;
            let slots_ref = &slots;
            let next_job = std::sync::atomic::AtomicUsize::new(0);
            let next_ref = &next_job;
            // Use `std::thread::scope` (NOT `shared_pool().for_each_claimed`) because `compile_dirty_scc`
            // may invoke `concorde_opt::inline::run`, which internally uses `shared_pool()`.
            std::thread::scope(|s| {
                for _ in 0..n_w {
                    s.spawn(move || {
                        // SAFETY: `m` outlives this synchronous `thread::scope` barrier and is read-only.
                        let m_ref = unsafe { m_ptr.get() };
                        let mut scratch = Vec::new();
                        loop {
                            let idx = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if idx >= n_jobs {
                                break;
                            }
                            let (members, keys) = &jobs_ref[idx];
                            let res = compile_dirty_scc(
                                members,
                                keys.as_deref(),
                                lifted_ref,
                                bh_ref,
                                cg_ref,
                                m_ref,
                                syms_ref,
                                sec_ref,
                                cfg_ref,
                                mem_ids,
                                rodata_opt,
                                &mut scratch,
                            );
                            let _ = slots_ref[idx].set(res);
                        }
                    });
                }
            });
            slots.into_iter().map(|s| s.into_inner().unwrap()).collect()
        };

        for group in wave_results {
            for cm in group {
                summaries[cm.fid] = Some(cm.summary);
                if let Some(enc) = cm.encoded {
                    new_entries.push(enc);
                }
                if let Some(nf) = cm.native {
                    native[cm.fid] = Some(nf);
                }
            }
        }
    }

    // 5. Single atomic batched flush (0 disk writes on 100% cache hit!).
    if !new_entries.is_empty() {
        let _ = store.save_pack_merged(loaded_pack.as_ref(), &new_entries);
    }

    report.native_fns = native.iter().filter(|n| n.is_some()).count();
    if cfg.hot_cold_layout {
        m.func_order = concorde_opt::layout::compute_func_order(&lifted, m);
    }
    if m.has_nonnull {
        for (_, &(lo, hi)) in native.iter().zip(&fn_ranges).filter(|(f, _)| f.is_none()) {
            m.clear_nonnull(lo as usize..hi as usize);
        }
    }
    if report.native_fns > 0 {
        m.native_fns = native;
        m.strip_plan = None;
    } else if !m.func_order.is_empty() {
        m.strip_plan = None;
    }
    report.opt_ms = t0.elapsed().as_secs_f64() * 1000.0;
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use concorde_codegen::builder::FuncBuilder;
    use concorde_codegen::ir::{Caps, FuncId, ModuleBuf};
    use concorde_codegen::opcodes::*;

    /// Emits a small arithmetic leaf function `fn name(x: i64) -> i64 { x * mul + add }` into `m`.
    fn push_leaf_fn(m: &mut ModuleBuf, name: &str, mul: i64, add: i64) -> FuncId {
        let fid = m.declare_func();
        m.names.push(name.into());
        let mut b = FuncBuilder::new(m, fid, 0);
        let x = b.param(TY_I64, 0);
        let c_mul = b.konst_new(TY_I64, mul as u64);
        let prod = b.bin_new(OP_MUL, TY_I64, x, c_mul);
        let c_add = b.konst_new(TY_I64, add as u64);
        let res = b.bin_new(OP_ADD, TY_I64, prod, c_add);
        b.ret_val(TY_I64, res);
        b.finish();
        fid
    }

    /// Emits a caller `fn name(x: i64) -> i64 { callee(x) + bias }` into `m`.
    fn push_caller_fn(m: &mut ModuleBuf, name: &str, callee: FuncId, bias: i64) -> FuncId {
        let fid = m.declare_func();
        m.names.push(name.into());
        let mut b = FuncBuilder::new(m, fid, 0);
        let x = b.param(TY_I64, 0);
        let r = b.call(callee, &[(TY_I64, x)], Some(TY_I64)).expect("call ret");
        let c_bias = b.konst_new(TY_I64, bias as u64);
        let res = b.bin_new(OP_ADD, TY_I64, r, c_bias);
        b.ret_val(TY_I64, res);
        b.finish();
        fid
    }

    /// Builds a 12-function multi-SCC module: 6 independent `(leaf_k, caller_k)` pairs.
    /// `leaf0_add` controls the single-line constant in `leaf_0`; `prepend_extra` inserts an
    /// unrelated function at index 0 to shift ALL `FuncId`s by +1.
    fn build_12_fn_module(leaf0_add: i64, prepend_extra: bool) -> ModuleBuf {
        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 2048, funcs: 32, blocks: 64 }).expect("ModuleBuf::new");
        if prepend_extra {
            push_leaf_fn(&mut m, "inserted_at_zero", 11, 7);
        }
        for k in 0..6 {
            let add = if k == 0 { leaf0_add } else { (k as i64) * 10 + 3 };
            let leaf_id = push_leaf_fn(&mut m, &format!("leaf_{k}"), (k as i64) + 2, add);
            let _caller_id = push_caller_fn(&mut m, &format!("caller_{k}"), leaf_id, (k as i64) + 100);
        }
        m.entry_func = (m.n_funcs - 1) as u32;
        m
    }

    #[test]
    fn tarjan_scc_bottom_up_order_and_cycle_grouping() {
        // Graph: 0 -> 1, 1 -> 2, 2 -> 1 (SCC {1, 2}), 2 -> 3 (leaf SCC {3}).
        let cg = CallGraph {
            n_funcs: 4,
            callees: vec![vec![1], vec![2], vec![1, 3], vec![]],
        };
        let sccs = cg.compute_sccs();
        assert_eq!(sccs.len(), 3);
        let pos = |node: usize| sccs.iter().position(|c| c.contains(&node)).unwrap();
        assert!(pos(3) < pos(1), "leaf callee 3 must precede SCC {{1,2}}");
        assert_eq!(pos(1), pos(2), "mutually recursive 1 and 2 must share one SCC");
        assert!(pos(1) < pos(0), "callee SCC {{1,2}} must precede caller 0");
    }

    #[test]
    fn incremental_o3_cold_warm_and_one_line_leaf_edit_bit_exact() {
        let dir = std::env::temp_dir().join(format!("concorde-inc-opt-e2e-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let store = IncOptStore::at(dir.clone());
        let mut ocfg = OptConfig::for_mode_target(3, OptTarget::Arm64Macos);
        ocfg.fat_lto_inline = true;

        // 1. Cold build (0 hits, 12 misses).
        let mut m_cold = build_12_fn_module(1, false);
        let r_cold = optimize_incremental_sccs(&mut m_cold, ocfg, &store);
        assert_eq!(r_cold.lifted_fns, 12);
        assert_eq!(r_cold.fn_hits, 0);
        assert_eq!(r_cold.fn_misses, 12);
        assert_eq!(r_cold.native_fns, 12);

        // 2. Warm no-op rebuild (12/12 = 100% cache hit, bit-exact identical ARM64 machine code).
        let mut m_warm = build_12_fn_module(1, false);
        let r_warm = optimize_incremental_sccs(&mut m_warm, ocfg, &store);
        assert_eq!(r_warm.fn_hits, 12);
        assert_eq!(r_warm.fn_misses, 0);
        assert_eq!(m_warm.native_fns, m_cold.native_fns);

        // 3. 1-line edit to `leaf_0`: ONLY `leaf_0` + `caller_0` rebuild (2/12), `10/12` (83.3%) hit cache!
        let mut m_inc_edit = build_12_fn_module(999, false);
        let r_edit = optimize_incremental_sccs(&mut m_inc_edit, ocfg, &store);
        assert_eq!(r_edit.fn_hits, 10, "10 unchanged fns must skip inline+mid+back");
        assert_eq!(r_edit.fn_misses, 2, "only edited leaf_0 and its caller_0 may rebuild");
        assert!(r_edit.skip_rate() > 0.80);

        // Compare incremental result against a fresh clean cold `-O3` build of the edited module: 100% bit-exact!
        let fresh_dir = std::env::temp_dir().join(format!("concorde-inc-opt-fresh-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&fresh_dir);
        let fresh_store = IncOptStore::at(fresh_dir.clone());
        let mut m_fresh_edit = build_12_fn_module(999, false);
        let r_fresh = optimize_incremental_sccs(&mut m_fresh_edit, ocfg, &fresh_store);
        assert_eq!(r_fresh.fn_misses, 12);
        assert_eq!(
            m_inc_edit.native_fns, m_fresh_edit.native_fns,
            "1-line incremental -O3 build must be 100% bit-exact identical to a fresh clean build"
        );

        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&fresh_dir);
    }

    #[test]
    fn shifted_func_ids_rebind_symbolically_and_stay_bit_exact() {
        let dir = std::env::temp_dir().join(format!("concorde-inc-opt-shift-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let store = IncOptStore::at(dir.clone());
        let mut ocfg = OptConfig::for_mode_target(3, OptTarget::Arm64Macos);
        // Disable inlining so `caller_k` retains direct `NativeReloc::CallFunc` targeting `leaf_k`!
        ocfg.fat_lto_inline = false;

        let mut m_base = build_12_fn_module(1, false);
        let r_base = optimize_incremental_sccs(&mut m_base, ocfg, &store);
        assert_eq!(r_base.fn_misses, 12);

        // Insert a brand-new function at FuncId(0), shifting all 12 existing functions' FuncIds by +1!
        let mut m_shifted = build_12_fn_module(1, true);
        let r_shifted = optimize_incremental_sccs(&mut m_shifted, ocfg, &store);
        assert_eq!(r_shifted.fn_hits, 12, "all 12 unchanged fns must still hit cache despite shifted FuncIds");
        assert_eq!(r_shifted.fn_misses, 1, "only newly inserted fn at index 0 should compile");

        // Verify bit-exact equivalence (including rebound `CallFunc` targets!) vs fresh cold build.
        let fresh_dir = std::env::temp_dir().join(format!("concorde-inc-opt-shift-fresh-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&fresh_dir);
        let mut m_fresh = build_12_fn_module(1, true);
        optimize_incremental_sccs(&mut m_fresh, ocfg, &IncOptStore::at(fresh_dir.clone()));
        assert_eq!(m_shifted.native_fns, m_fresh.native_fns);

        // Explicitly check that `caller_0` (now FuncId 2) calls `leaf_0` (now FuncId 1), NOT old FuncId 0!
        let caller0_nf = m_shifted.native_fns[2].as_ref().expect("caller_0 native");
        assert!(
            caller0_nf
                .relocs
                .iter()
                .any(|r| matches!(r, NativeReloc::CallFunc { func: 1, .. })),
            "caller_0 CallFunc must be rebound to shifted leaf_0 FuncId(1), got {:?}",
            caller0_nf.relocs
        );

        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&fresh_dir);
    }

    #[test]
    fn hostile_invalidation_opt_config_abi_pin_and_corrupt_crc_eviction() {
        let dir = std::env::temp_dir().join(format!("concorde-inc-opt-hostile-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let store = IncOptStore::at(dir.clone());
        let o3 = OptConfig::for_mode_target(3, OptTarget::Arm64Macos);
        let o2 = OptConfig::for_mode_target(2, OptTarget::Arm64Macos);

        // Populate under -O3 with compiler_id=100.
        let mut m1 = build_12_fn_module(1, false);
        let r1 = optimize_incremental_sccs_with_compiler_id(&mut m1, o3, &store, 100);
        assert_eq!(r1.fn_misses, 12);

        // Switching -O3 -> -O2 must miss 100% (never reuse -O3 machine code under -O2).
        let mut m2 = build_12_fn_module(1, false);
        let r2 = optimize_incremental_sccs_with_compiler_id(&mut m2, o2, &store, 100);
        assert_eq!(r2.fn_hits, 0);
        assert_eq!(r2.fn_misses, 12);

        // Changing global ABI pin (`compiler_id=200`) must miss 100%.
        let mut m3 = build_12_fn_module(1, false);
        let r3 = optimize_incremental_sccs_with_compiler_id(&mut m3, o3, &store, 200);
        assert_eq!(r3.fn_hits, 0);
        assert_eq!(r3.fn_misses, 12);

        // Corrupt `pack.ccoptpack` on disk: `store.load_pack` must auto-evict it and rebuild cleanly!
        let pack_file = store.pack_path();
        assert!(pack_file.is_file(), "batched pack.ccoptpack must exist");
        let mut raw = std::fs::read(&pack_file).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0xAA;
        std::fs::write(&pack_file, &raw).unwrap();
        assert!(store.load_pack().is_none(), "corrupt pack.ccoptpack must be rejected and evicted");
        assert!(!pack_file.exists(), "corrupt pack.ccoptpack must be auto-evicted");

        let mut m4 = build_12_fn_module(1, false);
        let r4 = optimize_incremental_sccs_with_compiler_id(&mut m4, o3, &store, 200);
        assert_eq!(r4.native_fns, 12);
        assert_eq!(m4.native_fns, m3.native_fns);
        assert!(pack_file.is_file(), "pack.ccoptpack must be rebuilt atomically after eviction");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parallel_64_fn_multi_wave_single_pack_and_leaf_edit_bit_exact() {
        let dir = std::env::temp_dir().join(format!("concorde-inc-opt-par64-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let store = IncOptStore::at(dir.clone());
        let ocfg = OptConfig::for_mode_target(3, OptTarget::Arm64Macos);

        // Build a 64-function 2-wave module: 32 independent leaves + 32 callers (`>= 16` triggers parallel waves!).
        let build_64 = |leaf0_k: i64| -> ModuleBuf {
            let ctx = concorde_gpu::MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 8192, funcs: 128, blocks: 256 }).expect("ModuleBuf::new");
            let mut leaves = Vec::with_capacity(32);
            for i in 0..32u32 {
                let k = if i == 0 { leaf0_k } else { (i as i64) * 3 + 7 };
                leaves.push(push_leaf_fn(&mut m, &format!("p_leaf_{i}"), (i as i64) + 2, k));
            }
            for i in 0..32usize {
                push_caller_fn(&mut m, &format!("p_caller_{i}"), leaves[i], (i as i64) + 100);
            }
            m.entry_func = (m.n_funcs - 1) as u32;
            m
        };

        let mut m_cold = build_64(11);
        let r_cold = optimize_incremental_sccs(&mut m_cold, ocfg, &store);
        assert_eq!(r_cold.fn_hits, 0);
        assert_eq!(r_cold.fn_misses, 64);
        assert_eq!(r_cold.native_fns, 64);

        // Verify ONLY 1 batched `pack.ccoptpack` file exists in `dir` (0 individual `.ccopt` files!).
        let files: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(files, vec!["pack.ccoptpack".to_string()], "must store single batched pack, got {files:?}");

        // Warm 100% no-op rebuild: 64/64 hits, 0 misses, bit-exact!
        let mut m_noop = build_64(11);
        let r_noop = optimize_incremental_sccs(&mut m_noop, ocfg, &store);
        assert_eq!(r_noop.fn_hits, 64);
        assert_eq!(r_noop.fn_misses, 0);
        assert_eq!(m_noop.native_fns, m_cold.native_fns);

        // Edit `p_leaf_0` only -> 62/64 cache hits, only `p_leaf_0` + `p_caller_0` recompiled, bit-exact vs fresh!
        let mut m_edit = build_64(99);
        let r_edit = optimize_incremental_sccs(&mut m_edit, ocfg, &store);
        assert_eq!(r_edit.fn_hits, 62);
        assert_eq!(r_edit.fn_misses, 2);

        let fresh_dir = std::env::temp_dir().join(format!("concorde-inc-opt-par64-fresh-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&fresh_dir);
        let mut m_fresh = build_64(99);
        optimize_incremental_sccs(&mut m_fresh, ocfg, &IncOptStore::at(fresh_dir.clone()));
        assert_eq!(m_edit.native_fns, m_fresh.native_fns);

        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&fresh_dir);
    }
}
