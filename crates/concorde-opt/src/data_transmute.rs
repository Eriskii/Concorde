//! P2-2: Provenance-checked closed-world data transmutation (`I-04b` AoS->SoA & hot/cold struct splitting).
//!
//! This module implements two tightly coupled layers over Concorde's typed SSA IR (`SsaFn`):
//!
//! 1. **Formal Closed-World Provenance & Escape Verifier** ([`verify_container_provenance`]):
//!    Proves that a container (`Vec<T>`, `Box<[T]>`, `TypedArena<T>`, or closed-world internal slice
//!    `(base_ptr, len)`) with element stride `>= 32 B` NEVER escapes to:
//!    - `#[repr(C)]` or `#[repr(packed)]` layout contracts,
//!    - FFI / external calls (`CallTarget::Ext`, `CallTarget::Indirect`, exported functions),
//!    - raw pointer casts (`ptr as usize` / `Bitcast(Ptr -> I64)`), element `&T`/`&[T]` escapes,
//!      or arbitrary pointer-identity comparisons,
//!    - `mem::transmute`, `MemCpy`, `VecLoad`/`VecStore` spanning fields, or straddling/misaligned loads,
//!    - `size_of::<T>()` / `align_of::<T>()` reflection,
//!    - atomic / cross-thread memory operations (`AtomicLoad`, `AtomicStore`, `AtomicRmw`, `AtomicCas`),
//!    - non-affine dynamic pointer arithmetic.
//!
//!    Every accepted container receives a [`ProvenanceCertificate`] recording loop-depth-weighted
//!    per-field access counts, verified hot/cold skew (`>= 4×`), and a sound [`TransmutePlan`].
//!
//! 2. **Automatic `I-04b` SSA IR Transmuter** ([`apply_transmutation`], [`transmute_fn`],
//!    [`transmute_module`]):
//!    Transforms certified containers into either:
//!    - **`HotColdSplit`**: single contiguous allocation `[hot_array | cold_array]` where hot fields
//!      pack densely at stride `hot_stride` starting at `base` (zero extra `malloc`/`free`, zero
//!      addressing overhead on the hot plane!) and cold fields live at `base + align_up(len * hot_stride)`.
//!    - **`FullSoA`**: contiguous unit-stride field planes `[plane_0 | plane_1 | ...]` enabling
//!      sequential cache-line utilization and 128-bit NEON vectorization.
//!
//!    Every transformed `SsaFn` is immediately verified with [`SsaFn::verify`] with automatic rollback
//!    on any invariant violation.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use concorde_codegen::ir::{ModuleBuf, RelocTarget};
use crate::attrs::FnAttrs;
use crate::ir::{
    AbiReg, Block, BlockId, CallTarget, DomTree, GlobalKind, ICmpOp, Inst, IntBinOp, Phi, SlotId,
    SsaFn, Terminator, Ty, Val,
};
use crate::loops::{LoopForest, NONE as NO_LOOP};

/// Minimum struct byte stride eligible for `I-04b` hot/cold splitting or AoS->SoA transmutation.
pub const MIN_SPLIT_STRIDE: u32 = 32;

/// Minimum ratio between hottest field access weight and coldest accessed field weight for splitting.
pub const MIN_HOT_COLD_SKEW: u64 = 4;

/// Description of one field inside a candidate struct layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FieldDesc {
    pub name: &'static str,
    pub orig_off: u32,
    pub size: u32,
    pub align: u32,
    /// Scalar SSA type for scalar fields, or `None` for opaque aggregate/cold payloads.
    pub ty: Option<Ty>,
}

impl FieldDesc {
    /// Creates a scalar field descriptor with natural alignment equal to `ty.bytes()`.
    pub const fn scalar(name: &'static str, orig_off: u32, ty: Ty) -> Self {
        let size = ty.bytes();
        Self { name, orig_off, size, align: size, ty: Some(ty) }
    }

    /// Creates an opaque aggregate field descriptor (e.g. cold diagnostic/span payload).
    pub const fn opaque(name: &'static str, orig_off: u32, size: u32, align: u32) -> Self {
        Self { name, orig_off, size, align, ty: None }
    }
}

/// Closed-world layout and type-level provenance metadata for a container's element struct `T`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StructLayoutModel {
    pub stride: u32,
    pub align: u32,
    pub repr_c: bool,
    pub repr_packed: bool,
    pub has_size_of_reflection: bool,
    pub has_ffi_boundary: bool,
    pub has_transmute: bool,
    pub fields: Vec<FieldDesc>,
}

impl StructLayoutModel {
    /// Finds the exact field matching byte offset `off` and access width `access_bytes`.
    /// Returns `None` for any partial, misaligned, out-of-bounds, or cross-field straddling access.
    pub fn field_at(&self, off: i64, access_bytes: u32) -> Option<usize> {
        if off < 0 || access_bytes == 0 {
            return None;
        }
        let off = u32::try_from(off).ok()?;
        let end = off.checked_add(access_bytes)?;
        if end > self.stride {
            return None;
        }
        self.fields
            .iter()
            .position(|f| f.orig_off == off && f.size == access_bytes && f.ty.is_some())
    }

    /// Verifies that all declared fields are in-bounds, properly aligned, and mutually non-overlapping.
    pub fn validate_fields(&self) -> bool {
        if self.stride == 0 || !self.align.is_power_of_two() || self.fields.is_empty() {
            return false;
        }
        let mut ranges: Vec<(u32, u32)> = Vec::with_capacity(self.fields.len());
        for f in &self.fields {
            if f.size == 0 || !f.align.is_power_of_two() {
                return false;
            }
            let Some(end) = f.orig_off.checked_add(f.size) else {
                return false;
            };
            if end > self.stride || f.orig_off % f.align != 0 {
                return false;
            }
            ranges.push((f.orig_off, end));
        }
        ranges.sort_unstable();
        for w in ranges.windows(2) {
            if w[0].1 > w[1].0 {
                return false;
            }
        }
        true
    }
}

/// Identifies the SSA root of a candidate closed-world container inside an [`SsaFn`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContainerRoot {
    /// Closed-world internal container passed as `(base_ptr, element_count)` parameters.
    Param { base: Val, len: Val },
    /// Heap allocation (`alloc(len * stride)`) created and consumed inside the function.
    HeapAlloc { alloc_block: BlockId, alloc_inst: usize, base: Val, len: Val },
}

impl ContainerRoot {
    #[inline]
    pub const fn base(self) -> Val {
        match self {
            ContainerRoot::Param { base, .. } | ContainerRoot::HeapAlloc { base, .. } => base,
        }
    }

    #[inline]
    pub const fn len(self) -> Val {
        match self {
            ContainerRoot::Param { len, .. } | ContainerRoot::HeapAlloc { len, .. } => len,
        }
    }
}

/// Specification of a container candidate submitted to the provenance verifier & transmuter.
#[derive(Clone, Debug)]
pub struct ContainerSpec {
    pub root: ContainerRoot,
    pub layout: StructLayoutModel,
    /// When `true`, requests `FullSoA` (one contiguous plane per field) if all fields are scalar;
    /// otherwise selects `HotColdSplit` (or `FullSoA` automatically when a single scalar field is hot).
    pub prefer_full_soa: bool,
}

/// Formal soundness rejection reason produced by [`verify_container_provenance`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EscapeReason {
    /// Element struct carries `#[repr(C)]` or `#[repr(packed)]`.
    ReprCOrPacked,
    /// Element stride is below `MIN_SPLIT_STRIDE` (`32 B`) or layout fields are invalid.
    StructTooSmall { stride: u32 },
    /// Element type participates in `size_of::<T>()` / `align_of::<T>()` reflection.
    SizeOfAlignOfReflection,
    /// Container pointer or type escapes across an FFI, indirect call, or exported function boundary.
    FfiOrExportEscape,
    /// Pointer is cast to integer (`ptr as usize`), stored to memory, returned, compared for identity,
    /// or leaked as `&T` / `&[T]` to a non-deallocator call.
    RawPtrCastOrIntEscape,
    /// Element memory participates in `transmute`, `MemCpy`, multi-field `VecLoad`/`VecStore`,
    /// or partial/straddling field accesses.
    TransmuteOrOpaqueMemOp,
    /// Element memory is accessed with atomic instructions (possible cross-thread sharing).
    AtomicOrThreadEscape,
    /// Non-affine pointer arithmetic or incompatible `Phi`/`Select` merge could not be statically proven.
    UnknownDynamicOffset,
    /// No verified field accesses were observed on the container.
    NoFieldAccesses,
    /// Hot-vs-cold access skew is below `MIN_HOT_COLD_SKEW` (`4×`) or hot stride would not shrink.
    InsufficientHotColdSkew { max_hot_weight: u64, max_cold_weight: u64 },
}

/// Data layout transmutation mode selected for a certified container.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransmuteMode {
    /// Two contiguous planes in one buffer: `[hot_array | cold_array]`.
    HotColdSplit,
    /// Full Structure-of-Arrays: one contiguous unit-stride plane per field.
    FullSoA,
}

/// Layout geometry of one contiguous plane in a transformed buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlaneLayout {
    pub stride: u32,
    pub align: u32,
}

/// Per-field mapping from original AoS layout to its transformed plane and offset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FieldMapping {
    pub orig_field_idx: usize,
    pub is_hot: bool,
    pub plane_idx: usize,
    pub plane_stride: u32,
    pub new_field_off: u32,
}

/// Complete, verified memory-layout plan for `HotColdSplit` or `FullSoA`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransmutePlan {
    pub mode: TransmuteMode,
    pub orig_stride: u32,
    pub planes: Vec<PlaneLayout>,
    pub field_map: Vec<FieldMapping>,
    pub hot_field_count: usize,
    pub cold_field_count: usize,
    pub hot_weight: u64,
    pub cold_weight: u64,
}

impl TransmutePlan {
    /// Computes `(plane_byte_offsets, total_bytes)` for `len` elements in a single contiguous buffer.
    /// Matches the exact arithmetic emitted into SSA IR by [`apply_transmutation`].
    pub fn compute_plane_offsets(&self, len: usize) -> (Vec<usize>, usize) {
        let mut offsets = Vec::with_capacity(self.planes.len());
        let mut cursor = 0usize;
        for plane in &self.planes {
            let align = plane.align.max(1) as usize;
            cursor = align_up_usize(cursor, align);
            offsets.push(cursor);
            cursor = cursor.checked_add(len * (plane.stride as usize)).expect("plane size overflow");
        }
        (offsets, cursor)
    }

    /// Hot-plane stride reduction factor (`orig_stride / hot_plane_stride`).
    pub fn cache_line_reduction(&self) -> f64 {
        let hot_stride = self.planes.first().map_or(self.orig_stride, |p| p.stride).max(1);
        self.orig_stride as f64 / hot_stride as f64
    }

    /// Packs a raw AoS byte buffer (`len * orig_stride` bytes) into this plan's split/SoA buffer.
    pub fn pack_aos(&self, layout: &StructLayoutModel, aos: &[u8], len: usize) -> Vec<u8> {
        assert_eq!(aos.len(), len * (self.orig_stride as usize));
        let (plane_offs, total_bytes) = self.compute_plane_offsets(len);
        let mut out = vec![0u8; total_bytes];
        for i in 0..len {
            let elem_src = i * (self.orig_stride as usize);
            for fm in &self.field_map {
                let fd = &layout.fields[fm.orig_field_idx];
                let src_off = elem_src + (fd.orig_off as usize);
                let dst_off = plane_offs[fm.plane_idx]
                    + i * (fm.plane_stride as usize)
                    + (fm.new_field_off as usize);
                let sz = fd.size as usize;
                out[dst_off..dst_off + sz].copy_from_slice(&aos[src_off..src_off + sz]);
            }
        }
        out
    }

    /// Unpacks a transformed split/SoA byte buffer back into the original AoS byte layout.
    pub fn unpack_to_aos(&self, layout: &StructLayoutModel, packed: &[u8], len: usize) -> Vec<u8> {
        let (plane_offs, total_bytes) = self.compute_plane_offsets(len);
        assert_eq!(packed.len(), total_bytes);
        let mut aos = vec![0u8; len * (self.orig_stride as usize)];
        for i in 0..len {
            let elem_dst = i * (self.orig_stride as usize);
            for fm in &self.field_map {
                let fd = &layout.fields[fm.orig_field_idx];
                let dst_off = elem_dst + (fd.orig_off as usize);
                let src_off = plane_offs[fm.plane_idx]
                    + i * (fm.plane_stride as usize)
                    + (fm.new_field_off as usize);
                let sz = fd.size as usize;
                aos[dst_off..dst_off + sz].copy_from_slice(&packed[src_off..src_off + sz]);
            }
        }
        aos
    }
}

/// Verified memory access site recorded during provenance analysis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AccessKind {
    Indexed { idx: Val },
    PtrIv { iv_phi: Val },
    BaseFixed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct VerifiedAccess {
    block: BlockId,
    inst_idx: usize,
    field_idx: usize,
    kind: AccessKind,
}

/// Description of a verified strength-reduced pointer induction variable (`p = phi(init, p + stride)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct VerifiedPtrIv {
    header: BlockId,
    phi_val: Val,
    init_block: BlockId,
    init_val: Val,
    init_off: i64,
    step_block: BlockId,
    step_inst_idx: usize,
    step_val: Val,
}

/// Description of a verified loop end-pointer (`end = base + len * orig_stride + off`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct VerifiedEndPtr {
    block: BlockId,
    inst_idx: usize,
    val: Val,
    len_val: Val,
    field_off: i64,
}

/// Formal provenance certificate issued when a container passes all closed-world soundness checks.
#[derive(Clone, Debug)]
pub struct ProvenanceCertificate {
    pub root: ContainerRoot,
    pub plan: TransmutePlan,
    pub verified_accesses: usize,
    pub hot_accesses: usize,
    pub cold_accesses: usize,
    accesses: Vec<VerifiedAccess>,
    ptr_ivs: Vec<VerifiedPtrIv>,
    end_ptrs: Vec<VerifiedEndPtr>,
    /// Derived values that may become dead once accesses are rewritten.
    derived_addrs: Vec<Val>,
}

/// Aggregate statistics from running `data_transmute` over a module.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TransmuteStats {
    pub candidates_checked: usize,
    pub certified_hot_cold: usize,
    pub certified_full_soa: usize,
    pub rejected: usize,
    pub accesses_rewritten: usize,
    pub rollbacks: usize,
}

// ============================================================================
// Internal Provenance Lattice
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PtrOrigin {
    /// Exact container base pointer (`base + 0`).
    Base,
    /// Constant byte offset from base (`base + field_off`, i.e., element 0).
    BaseOff { field_off: i64 },
    /// Affine indexed element pointer (`base + idx * stride + field_off`).
    ElemAddr { idx: Val, field_off: i64 },
    /// Strength-reduced pointer induction variable (`iv_phi + field_off`).
    PtrIv { iv_phi: Val, field_off: i64 },
    /// Pointer-IV step value (`iv_phi + stride`, used only as the latch input to `iv_phi`).
    PtrIvStep { iv_phi: Val },
}

impl PtrOrigin {
    #[inline]
    fn add_const_off(self, delta: i64) -> Option<Self> {
        match self {
            PtrOrigin::Base => Some(PtrOrigin::BaseOff { field_off: delta }),
            PtrOrigin::BaseOff { field_off } => {
                Some(PtrOrigin::BaseOff { field_off: field_off.checked_add(delta)? })
            }
            PtrOrigin::ElemAddr { idx, field_off } => {
                Some(PtrOrigin::ElemAddr { idx, field_off: field_off.checked_add(delta)? })
            }
            PtrOrigin::PtrIv { iv_phi, field_off } => {
                Some(PtrOrigin::PtrIv { iv_phi, field_off: field_off.checked_add(delta)? })
            }
            PtrOrigin::PtrIvStep { .. } => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ScaledIndex {
    idx: Val,
    scale: u64,
}

/// Checks whether a call target is a known deallocator (`_free` / `__rdl_dealloc`) whose parameter
/// register `reg` is proven `no_capture` and safely accepts the exact container `base` pointer.
fn is_known_dealloc_target(target: CallTarget, reg: AbiReg, fn_attrs: Option<&[FnAttrs]>) -> bool {
    let AbiReg::Gpr(r) = reg else {
        return false;
    };
    if r > 8 {
        return false;
    }
    match target {
        CallTarget::Direct(fid) => fn_attrs
            .and_then(|a| a.get(fid as usize))
            .is_some_and(|at| (at.no_capture & (1u16 << r)) != 0),
        CallTarget::Ext(_) | CallTarget::Indirect(_) => false,
    }
}

#[inline]
const fn align_up_u32(val: u32, align: u32) -> u32 {
    let a = if align == 0 { 1 } else { align };
    (val + a - 1) & !(a - 1)
}

#[inline]
const fn align_up_usize(val: usize, align: usize) -> usize {
    let a = if align == 0 { 1 } else { align };
    (val + a - 1) & !(a - 1)
}

/// Computes `(preds, block_weights)` from `DomTree` and `LoopForest` (`10^depth`).
fn compute_block_weights(f: &SsaFn) -> (DomTree, Vec<u64>) {
    let dom = DomTree::compute(f);
    let mut preds: Vec<Vec<BlockId>> = vec![Vec::new(); f.blocks.len()];
    for (bi, b) in f.blocks.iter().enumerate() {
        let src = BlockId(bi as u32);
        b.for_each_succ(|dst| preds[dst.index()].push(src));
    }
    let loops = LoopForest::build(f, &dom, &preds);
    let mut weights = vec![1u64; f.blocks.len()];
    for (bi, w) in weights.iter_mut().enumerate() {
        let lid = loops.of_block[bi];
        let depth = if lid == NO_LOOP {
            f.blocks[bi].loop_depth
        } else {
            loops.loops[lid as usize].depth
        };
        *w = 10u64.saturating_pow(depth.min(6) as u32);
    }
    (dom, weights)
}

/// Collects constant integer definitions (`Const`) and scaled index expressions (`idx * stride`
/// or `idx << log2(stride)`) across the function.
fn collect_constants_and_scaled_indices(
    f: &SsaFn,
    dom: &DomTree,
    stride: u64,
) -> (Vec<Option<u64>>, Vec<Option<ScaledIndex>>) {
    let n = f.val_ty.len();
    let mut consts = vec![None; n];
    let mut scaled = vec![None; n];
    let stride_shift = if stride.is_power_of_two() { Some(stride.trailing_zeros() as u64) } else { None };

    for &bid in &dom.rpo {
        for inst in &f.blocks[bid.index()].insts {
            match *inst {
                Inst::Const { dst, val, .. } => {
                    consts[dst.index()] = Some(val);
                }
                Inst::Copy { dst, src, .. } => {
                    consts[dst.index()] = consts[src.index()];
                    scaled[dst.index()] = scaled[src.index()];
                }
                Inst::IntBinImm { dst, op: IntBinOp::Mul, lhs, imm, .. } if imm == stride => {
                    scaled[dst.index()] = Some(ScaledIndex { idx: lhs, scale: stride });
                }
                Inst::IntBinImm { dst, op: IntBinOp::Shl, lhs, imm, .. }
                    if stride_shift == Some(imm) =>
                {
                    scaled[dst.index()] = Some(ScaledIndex { idx: lhs, scale: stride });
                }
                Inst::IntBin { dst, op: IntBinOp::Mul, lhs, rhs, .. } => {
                    if consts[rhs.index()] == Some(stride) {
                        scaled[dst.index()] = Some(ScaledIndex { idx: lhs, scale: stride });
                    } else if consts[lhs.index()] == Some(stride) {
                        scaled[dst.index()] = Some(ScaledIndex { idx: rhs, scale: stride });
                    }
                }
                Inst::IntBin { dst, op: IntBinOp::Shl, lhs, rhs, .. } => {
                    if stride_shift.is_some() && consts[rhs.index()] == stride_shift {
                        scaled[dst.index()] = Some(ScaledIndex { idx: lhs, scale: stride });
                    }
                }
                _ => {}
            }
        }
    }
    (consts, scaled)
}

/// Checks if a loop header phi `p = phi [(init_bb, init_v), (latch_bb, step_v)]` is a clean
/// strength-reduced pointer induction variable stepping by exactly `orig_stride`.
fn match_ptr_iv_phi(
    f: &SsaFn,
    header: BlockId,
    phi: &Phi,
    origins: &[Option<PtrOrigin>],
    consts: &[Option<u64>],
    orig_stride: i64,
) -> Option<VerifiedPtrIv> {
    if phi.ty != Ty::Ptr || phi.args.len() != 2 {
        return None;
    }
    // Try both orderings of (init_arg, step_arg).
    for (init_i, step_i) in [(0, 1), (1, 0)] {
        let (init_block, init_val) = phi.args[init_i];
        let (step_block, step_val) = phi.args[step_i];
        let init_off = match origins[init_val.index()] {
            Some(PtrOrigin::Base) => 0i64,
            Some(PtrOrigin::BaseOff { field_off }) => field_off,
            _ => continue,
        };
        // Locate defining instruction of `step_val` and confirm `step_val == phi.dst + orig_stride`.
        let step_b = &f.blocks[step_block.index()];
        for (ii, inst) in step_b.insts.iter().enumerate() {
            let is_match = match *inst {
                Inst::IntBinImm { dst, ty: Ty::Ptr, op: IntBinOp::Add, lhs, imm }
                    if dst == step_val && lhs == phi.dst && imm as i64 == orig_stride =>
                {
                    true
                }
                Inst::IntBin { dst, ty: Ty::Ptr, op: IntBinOp::Add, lhs, rhs }
                    if dst == step_val =>
                {
                    (lhs == phi.dst && consts[rhs.index()].is_some_and(|c| c as i64 == orig_stride))
                        || (rhs == phi.dst
                            && consts[lhs.index()].is_some_and(|c| c as i64 == orig_stride))
                }
                _ => false,
            };
            if is_match {
                return Some(VerifiedPtrIv {
                    header,
                    phi_val: phi.dst,
                    init_block,
                    init_val,
                    init_off,
                    step_block,
                    step_inst_idx: ii,
                    step_val,
                });
            }
        }
    }
    None
}

/// Formally verifies closed-world provenance, non-escape, affine field indexing, and hot/cold
/// skew for `spec` inside `f`, returning either a [`ProvenanceCertificate`] or an exact
/// [`EscapeReason`].
pub fn verify_container_provenance(
    f: &SsaFn,
    spec: &ContainerSpec,
    fn_attrs: Option<&[FnAttrs]>,
) -> Result<ProvenanceCertificate, EscapeReason> {
    let layout = &spec.layout;

    // 1. Static struct & visibility preconditions.
    if layout.repr_c || layout.repr_packed {
        return Err(EscapeReason::ReprCOrPacked);
    }
    if layout.stride < MIN_SPLIT_STRIDE || !layout.validate_fields() {
        return Err(EscapeReason::StructTooSmall { stride: layout.stride });
    }
    if layout.has_size_of_reflection {
        return Err(EscapeReason::SizeOfAlignOfReflection);
    }
    if layout.has_ffi_boundary || f.is_exported {
        return Err(EscapeReason::FfiOrExportEscape);
    }
    if layout.has_transmute {
        return Err(EscapeReason::TransmuteOrOpaqueMemOp);
    }

    let base = spec.root.base();
    let len = spec.root.len();
    if !base.is_valid() || base.index() >= f.val_ty.len() || f.val_ty[base.index()] != Ty::Ptr {
        return Err(EscapeReason::UnknownDynamicOffset);
    }
    if !len.is_valid() || len.index() >= f.val_ty.len() {
        return Err(EscapeReason::UnknownDynamicOffset);
    }

    let (dom, block_weights) = compute_block_weights(f);
    let stride_u64 = layout.stride as u64;
    let stride_i64 = layout.stride as i64;
    let (consts, scaled) = collect_constants_and_scaled_indices(f, &dom, stride_u64);

    // 2. Fixed-point provenance propagation across RPO blocks and phis.
    let n_vals = f.val_ty.len();
    let mut origins: Vec<Option<PtrOrigin>> = vec![None; n_vals];
    origins[base.index()] = Some(PtrOrigin::Base);

    let mut ptr_ivs: Vec<VerifiedPtrIv> = Vec::new();
    let mut end_ptrs: Vec<VerifiedEndPtr> = Vec::new();
    let mut derived_addrs: Vec<Val> = Vec::new();

    for _iter in 0..8 {
        let mut changed = false;
        for &bid in &dom.rpo {
            let b = &f.blocks[bid.index()];
            for phi in &b.phis {
                let any_derived = phi.args.iter().any(|&(_, v)| origins[v.index()].is_some());
                if !any_derived || origins[phi.dst.index()].is_some() {
                    continue;
                }
                if let Some(iv) = match_ptr_iv_phi(f, bid, phi, &origins, &consts, stride_i64) {
                    origins[phi.dst.index()] =
                        Some(PtrOrigin::PtrIv { iv_phi: phi.dst, field_off: iv.init_off });
                    origins[iv.step_val.index()] = Some(PtrOrigin::PtrIvStep { iv_phi: phi.dst });
                    ptr_ivs.push(iv);
                    changed = true;
                } else {
                    // Reject arbitrary pointer phi merges (e.g. mixing container ptr with external ptr).
                    return Err(EscapeReason::UnknownDynamicOffset);
                }
            }

            for (ii, inst) in b.insts.iter().enumerate() {
                let Some(dst) = inst.dst() else { continue };
                if origins[dst.index()].is_some() {
                    continue;
                }
                let new_origin = match *inst {
                    Inst::Copy { src, .. } => origins[src.index()],
                    Inst::Bitcast { dst_ty, src, .. } if origins[src.index()].is_some() => {
                        if dst_ty != Ty::Ptr {
                            return Err(EscapeReason::RawPtrCastOrIntEscape);
                        }
                        origins[src.index()]
                    }
                    Inst::IntBinImm { ty: Ty::Ptr, op: IntBinOp::Add, lhs, imm, .. }
                        if origins[lhs.index()].is_some() =>
                    {
                        let orig = origins[lhs.index()].unwrap();
                        if matches!(orig, PtrOrigin::PtrIvStep { .. }) {
                            return Err(EscapeReason::UnknownDynamicOffset);
                        }
                        Some(orig.add_const_off(imm as i64).ok_or(EscapeReason::UnknownDynamicOffset)?)
                    }
                    Inst::IntBin { ty: Ty::Ptr, op: IntBinOp::Add, lhs, rhs, .. } => {
                        let (ptr_v, off_v) = if origins[lhs.index()].is_some() {
                            (lhs, rhs)
                        } else if origins[rhs.index()].is_some() {
                            (rhs, lhs)
                        } else {
                            continue;
                        };
                        if origins[off_v.index()].is_some() {
                            return Err(EscapeReason::RawPtrCastOrIntEscape);
                        }
                        let orig = origins[ptr_v.index()].unwrap();
                        if let Some(c) = consts[off_v.index()] {
                            Some(
                                orig.add_const_off(c as i64)
                                    .ok_or(EscapeReason::UnknownDynamicOffset)?,
                            )
                        } else if let Some(sc) = scaled[off_v.index()]
                            && sc.scale == stride_u64
                        {
                            match orig {
                                PtrOrigin::Base => {
                                    if sc.idx == len {
                                        end_ptrs.push(VerifiedEndPtr {
                                            block: bid,
                                            inst_idx: ii,
                                            val: dst,
                                            len_val: len,
                                            field_off: 0,
                                        });
                                    }
                                    Some(PtrOrigin::ElemAddr { idx: sc.idx, field_off: 0 })
                                }
                                PtrOrigin::BaseOff { field_off } => {
                                    if sc.idx == len {
                                        end_ptrs.push(VerifiedEndPtr {
                                            block: bid,
                                            inst_idx: ii,
                                            val: dst,
                                            len_val: len,
                                            field_off,
                                        });
                                    }
                                    Some(PtrOrigin::ElemAddr { idx: sc.idx, field_off })
                                }
                                _ => return Err(EscapeReason::UnknownDynamicOffset),
                            }
                        } else {
                            return Err(EscapeReason::UnknownDynamicOffset);
                        }
                    }
                    Inst::MAdd { ty: Ty::Ptr, lhs, rhs, acc, is_sub: false, .. }
                        if origins[acc.index()].is_some() =>
                    {
                        let orig = origins[acc.index()].unwrap();
                        let idx_val = if consts[rhs.index()] == Some(stride_u64) {
                            lhs
                        } else if consts[lhs.index()] == Some(stride_u64) {
                            rhs
                        } else {
                            return Err(EscapeReason::UnknownDynamicOffset);
                        };
                        match orig {
                            PtrOrigin::Base => {
                                if idx_val == len {
                                    end_ptrs.push(VerifiedEndPtr {
                                        block: bid,
                                        inst_idx: ii,
                                        val: dst,
                                        len_val: len,
                                        field_off: 0,
                                    });
                                }
                                Some(PtrOrigin::ElemAddr { idx: idx_val, field_off: 0 })
                            }
                            PtrOrigin::BaseOff { field_off } => {
                                if idx_val == len {
                                    end_ptrs.push(VerifiedEndPtr {
                                        block: bid,
                                        inst_idx: ii,
                                        val: dst,
                                        len_val: len,
                                        field_off,
                                    });
                                }
                                Some(PtrOrigin::ElemAddr { idx: idx_val, field_off })
                            }
                            _ => return Err(EscapeReason::UnknownDynamicOffset),
                        }
                    }
                    _ => None,
                };
                if let Some(orig) = new_origin {
                    origins[dst.index()] = Some(orig);
                    derived_addrs.push(dst);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    let is_derived = |v: Val| origins.get(v.index()).copied().flatten().is_some();
    let is_end_ptr = |v: Val| end_ptrs.iter().any(|e| e.val == v);

    // 3. Exhaustive escape & memory-access verification across EVERY instruction and terminator.
    let mut accesses: Vec<VerifiedAccess> = Vec::new();
    let mut field_weights = vec![0u64; layout.fields.len()];
    let mut field_counts = vec![0usize; layout.fields.len()];

    for &bid in &dom.rpo {
        let b = &f.blocks[bid.index()];
        let weight = block_weights[bid.index()];

        for (ii, inst) in b.insts.iter().enumerate() {
            match *inst {
                Inst::Load { ty, ptr, off, .. } if is_derived(ptr) => {
                    let orig = origins[ptr.index()].unwrap();
                    let (kind, field_off) = classify_access_origin(orig, off as i64)?;
                    let fi = layout
                        .field_at(field_off, ty.bytes())
                        .ok_or(EscapeReason::TransmuteOrOpaqueMemOp)?;
                    field_weights[fi] = field_weights[fi].saturating_add(weight);
                    field_counts[fi] += 1;
                    accesses.push(VerifiedAccess {
                        block: bid,
                        inst_idx: ii,
                        field_idx: fi,
                        kind,
                    });
                }
                Inst::Store { ty, ptr, off, val } => {
                    if is_derived(val) {
                        // Storing any container pointer into memory escapes its address!
                        return Err(EscapeReason::RawPtrCastOrIntEscape);
                    }
                    if is_derived(ptr) {
                        let orig = origins[ptr.index()].unwrap();
                        let (kind, field_off) = classify_access_origin(orig, off as i64)?;
                        let fi = layout
                            .field_at(field_off, ty.bytes())
                            .ok_or(EscapeReason::TransmuteOrOpaqueMemOp)?;
                        field_weights[fi] = field_weights[fi].saturating_add(weight);
                        field_counts[fi] += 1;
                        accesses.push(VerifiedAccess {
                            block: bid,
                            inst_idx: ii,
                            field_idx: fi,
                            kind,
                        });
                    }
                }
                Inst::LoadIdx { base: p, .. } | Inst::StoreIdx { base: p, .. } => {
                    if is_derived(p) {
                        return Err(EscapeReason::UnknownDynamicOffset);
                    }
                    if let Inst::StoreIdx { val, .. } = *inst
                        && is_derived(val)
                    {
                        return Err(EscapeReason::RawPtrCastOrIntEscape);
                    }
                }
                Inst::SlotStore { val, .. } if is_derived(val) => {
                    return Err(EscapeReason::RawPtrCastOrIntEscape);
                }
                Inst::MemCpy { dst, src, .. } if is_derived(dst) || is_derived(src) => {
                    return Err(EscapeReason::TransmuteOrOpaqueMemOp);
                }
                Inst::VecLoad { ptr, .. } if is_derived(ptr) => {
                    return Err(EscapeReason::TransmuteOrOpaqueMemOp);
                }
                Inst::VecStore { ptr, .. } if is_derived(ptr) => {
                    return Err(EscapeReason::TransmuteOrOpaqueMemOp);
                }
                Inst::AtomicLoad { ptr, .. }
                | Inst::AtomicStore { ptr, .. }
                | Inst::AtomicRmw { ptr, .. }
                | Inst::AtomicCas { ptr, .. }
                    if is_derived(ptr) =>
                {
                    return Err(EscapeReason::AtomicOrThreadEscape);
                }
                Inst::AtomicStore { val, .. } | Inst::AtomicRmw { val, .. } if is_derived(val) => {
                    return Err(EscapeReason::RawPtrCastOrIntEscape);
                }
                Inst::AtomicCas { expected, desired, .. }
                    if is_derived(expected) || is_derived(desired) =>
                {
                    return Err(EscapeReason::RawPtrCastOrIntEscape);
                }
                Inst::Call(ref ci) => {
                    if let CallTarget::Indirect(callee) = ci.target
                        && is_derived(callee)
                    {
                        return Err(EscapeReason::FfiOrExportEscape);
                    }
                    for &(arg_reg, _, arg) in &ci.args {
                        if !is_derived(arg) {
                            continue;
                        }
                        match ci.target {
                            CallTarget::Ext(_) | CallTarget::Indirect(_) => {
                                return Err(EscapeReason::FfiOrExportEscape);
                            }
                            CallTarget::Direct(_) => {
                                // Only allow exact `base` passed to a proven `no_capture` dealloc/helper
                                // when `root` is a local `HeapAlloc`! Element pointers (`&T`) never escape!
                                let ok_dealloc = matches!(spec.root, ContainerRoot::HeapAlloc { .. })
                                    && origins[arg.index()] == Some(PtrOrigin::Base)
                                    && is_known_dealloc_target(ci.target, arg_reg, fn_attrs);
                                if !ok_dealloc {
                                    return Err(EscapeReason::RawPtrCastOrIntEscape);
                                }
                            }
                        }
                    }
                }
                Inst::Bitcast { dst_ty, src, .. } if is_derived(src) => {
                    if dst_ty != Ty::Ptr {
                        return Err(EscapeReason::RawPtrCastOrIntEscape);
                    }
                }
                Inst::ICmp { op, lhs, rhs, .. } if is_derived(lhs) || is_derived(rhs) => {
                    if !is_sound_ptr_cmp(op, lhs, rhs, &origins, &consts, is_end_ptr) {
                        return Err(EscapeReason::RawPtrCastOrIntEscape);
                    }
                }
                Inst::ICmpImm { op, lhs, imm, .. } if is_derived(lhs) => {
                    if !(matches!(op, ICmpOp::Eq | ICmpOp::Ne)
                        && imm == 0
                        && origins[lhs.index()] == Some(PtrOrigin::Base))
                    {
                        return Err(EscapeReason::RawPtrCastOrIntEscape);
                    }
                }
                Inst::Select { cond, tval, fval, .. }
                    if is_derived(cond) || is_derived(tval) || is_derived(fval) =>
                {
                    return Err(EscapeReason::UnknownDynamicOffset);
                }
                Inst::Copy { .. }
                | Inst::IntBin { .. }
                | Inst::IntBinImm { .. }
                | Inst::MAdd { .. }
                | Inst::Prefetch { .. } => {
                    // Verify that any instruction consuming a derived pointer produced a tracked
                    // provenance entry (otherwise it performed unapproved pointer arithmetic!).
                    let mut uses_derived = false;
                    inst.for_each_use(|u| {
                        if is_derived(u) {
                            uses_derived = true;
                        }
                    });
                    if uses_derived {
                        let produced_tracked = inst.dst().is_some_and(is_derived);
                        if !produced_tracked && !matches!(inst, Inst::Prefetch { .. }) {
                            return Err(EscapeReason::RawPtrCastOrIntEscape);
                        }
                    }
                }
                _ => {
                    let mut uses_derived = false;
                    inst.for_each_use(|u| {
                        if is_derived(u) {
                            uses_derived = true;
                        }
                    });
                    if uses_derived {
                        return Err(EscapeReason::RawPtrCastOrIntEscape);
                    }
                }
            }
        }

        // Verify block terminator never leaks a derived pointer.
        match &b.term {
            Terminator::Ret(rets) => {
                if rets.iter().any(|&(_, _, v)| is_derived(v)) {
                    return Err(EscapeReason::RawPtrCastOrIntEscape);
                }
            }
            Terminator::TailCall { target, args } => {
                if let CallTarget::Indirect(v) = *target
                    && is_derived(v)
                {
                    return Err(EscapeReason::FfiOrExportEscape);
                }
                if args.iter().any(|&(_, _, v)| is_derived(v)) {
                    return Err(match target {
                        CallTarget::Ext(_) | CallTarget::Indirect(_) => {
                            EscapeReason::FfiOrExportEscape
                        }
                        CallTarget::Direct(_) => EscapeReason::RawPtrCastOrIntEscape,
                    });
                }
            }
            Terminator::BrICmp { op, lhs, rhs, .. } if is_derived(*lhs) || is_derived(*rhs) => {
                if !is_sound_ptr_cmp(*op, *lhs, *rhs, &origins, &consts, is_end_ptr) {
                    return Err(EscapeReason::RawPtrCastOrIntEscape);
                }
            }
            Terminator::BrICmpImm { op, lhs, imm, .. } if is_derived(*lhs) => {
                if !(matches!(op, ICmpOp::Eq | ICmpOp::Ne)
                    && *imm == 0
                    && origins[lhs.index()] == Some(PtrOrigin::Base))
                {
                    return Err(EscapeReason::RawPtrCastOrIntEscape);
                }
            }
            Terminator::BrIf { cond, .. } | Terminator::Switch { val: cond, .. }
                if is_derived(*cond) =>
            {
                return Err(EscapeReason::RawPtrCastOrIntEscape);
            }
            _ => {}
        }
    }

    if accesses.is_empty() {
        return Err(EscapeReason::NoFieldAccesses);
    }

    // 4. Build optimal Hot/Cold Split or Full SoA plan from verified weighted field profile.
    let plan = build_transmute_plan(layout, &field_weights, spec.prefer_full_soa)?;

    let mut hot_accesses = 0usize;
    let mut cold_accesses = 0usize;
    for acc in &accesses {
        if plan.field_map[acc.field_idx].is_hot {
            hot_accesses += 1;
        } else {
            cold_accesses += 1;
        }
    }
    let _ = field_counts;

    Ok(ProvenanceCertificate {
        root: spec.root,
        plan,
        verified_accesses: accesses.len(),
        hot_accesses,
        cold_accesses,
        accesses,
        ptr_ivs,
        end_ptrs,
        derived_addrs,
    })
}

fn classify_access_origin(orig: PtrOrigin, inst_off: i64) -> Result<(AccessKind, i64), EscapeReason> {
    match orig {
        PtrOrigin::Base => Ok((AccessKind::BaseFixed, inst_off)),
        PtrOrigin::BaseOff { field_off } => {
            let total = field_off.checked_add(inst_off).ok_or(EscapeReason::UnknownDynamicOffset)?;
            Ok((AccessKind::BaseFixed, total))
        }
        PtrOrigin::ElemAddr { idx, field_off } => {
            let total = field_off.checked_add(inst_off).ok_or(EscapeReason::UnknownDynamicOffset)?;
            Ok((AccessKind::Indexed { idx }, total))
        }
        PtrOrigin::PtrIv { iv_phi, field_off } => {
            let total = field_off.checked_add(inst_off).ok_or(EscapeReason::UnknownDynamicOffset)?;
            Ok((AccessKind::PtrIv { iv_phi }, total))
        }
        PtrOrigin::PtrIvStep { .. } => Err(EscapeReason::UnknownDynamicOffset),
    }
}

/// Permits ONLY null checks (`base == 0` / `base != 0`) and loop-bound comparisons between a
/// verified pointer IV and its matching `end_ptr` (`p < end` / `p != end`).
fn is_sound_ptr_cmp(
    op: ICmpOp,
    lhs: Val,
    rhs: Val,
    origins: &[Option<PtrOrigin>],
    consts: &[Option<u64>],
    is_end_ptr: impl Fn(Val) -> bool,
) -> bool {
    // Null check against constant 0 on `Base`.
    if matches!(op, ICmpOp::Eq | ICmpOp::Ne) {
        if origins[lhs.index()] == Some(PtrOrigin::Base) && consts[rhs.index()] == Some(0) {
            return true;
        }
        if origins[rhs.index()] == Some(PtrOrigin::Base) && consts[lhs.index()] == Some(0) {
            return true;
        }
    }
    // Loop bound check: `ptr_iv < end_ptr`, `ptr_iv != end_ptr`, `end_ptr > ptr_iv`, etc.
    let ordered_or_eq = matches!(
        op,
        ICmpOp::ULt | ICmpOp::ULe | ICmpOp::UGt | ICmpOp::UGe | ICmpOp::Eq | ICmpOp::Ne
    );
    if ordered_or_eq {
        let l_is_iv = matches!(
            origins[lhs.index()],
            Some(PtrOrigin::PtrIv { field_off: 0, .. } | PtrOrigin::PtrIvStep { .. })
        );
        let r_is_iv = matches!(
            origins[rhs.index()],
            Some(PtrOrigin::PtrIv { field_off: 0, .. } | PtrOrigin::PtrIvStep { .. })
        );
        if (l_is_iv && is_end_ptr(rhs)) || (r_is_iv && is_end_ptr(lhs)) {
            return true;
        }
    }
    false
}

/// Classifies fields into hot vs cold tiers and constructs a [`TransmutePlan`] (`FullSoA` or
/// `HotColdSplit`), rejecting candidates without `>= 4×` skew or strict hot-stride reduction.
fn build_transmute_plan(
    layout: &StructLayoutModel,
    field_weights: &[u64],
    prefer_full_soa: bool,
) -> Result<TransmutePlan, EscapeReason> {
    let max_hot = field_weights.iter().copied().max().unwrap_or(0);
    if max_hot == 0 {
        return Err(EscapeReason::NoFieldAccesses);
    }

    let mut is_hot = vec![false; layout.fields.len()];
    let mut hot_indices = Vec::new();
    let mut cold_indices = Vec::new();
    let mut hot_weight = 0u64;
    let mut cold_weight = 0u64;
    let mut max_cold_weight = 0u64;

    for (fi, &w) in field_weights.iter().enumerate() {
        if w > 0 && w.saturating_mul(MIN_HOT_COLD_SKEW) >= max_hot {
            is_hot[fi] = true;
            hot_indices.push(fi);
            hot_weight = hot_weight.saturating_add(w);
        } else {
            cold_indices.push(fi);
            cold_weight = cold_weight.saturating_add(w);
            max_cold_weight = max_cold_weight.max(w);
        }
    }

    if hot_indices.is_empty() || cold_indices.is_empty() {
        return Err(EscapeReason::InsufficientHotColdSkew {
            max_hot_weight: max_hot,
            max_cold_weight: max_hot,
        });
    }
    if max_cold_weight > 0 && max_hot < max_cold_weight.saturating_mul(MIN_HOT_COLD_SKEW) {
        return Err(EscapeReason::InsufficientHotColdSkew {
            max_hot_weight: max_hot,
            max_cold_weight,
        });
    }

    let all_scalar = layout.fields.iter().all(|f| f.ty.is_some());
    let use_full_soa = prefer_full_soa && all_scalar;

    if use_full_soa {
        // Place hottest fields first so Plane 0 is always a hot field at offset 0 (`base`)!
        let mut order: Vec<usize> = hot_indices.clone();
        order.extend_from_slice(&cold_indices);

        let mut planes = Vec::with_capacity(order.len());
        let mut field_map = vec![
            FieldMapping {
                orig_field_idx: 0,
                is_hot: false,
                plane_idx: 0,
                plane_stride: 0,
                new_field_off: 0,
            };
            layout.fields.len()
        ];

        for (pi, &fi) in order.iter().enumerate() {
            let fd = &layout.fields[fi];
            planes.push(PlaneLayout { stride: fd.size, align: fd.align });
            field_map[fi] = FieldMapping {
                orig_field_idx: fi,
                is_hot: is_hot[fi],
                plane_idx: pi,
                plane_stride: fd.size,
                new_field_off: 0,
            };
        }

        if planes[0].stride >= layout.stride {
            return Err(EscapeReason::InsufficientHotColdSkew {
                max_hot_weight: max_hot,
                max_cold_weight,
            });
        }

        return Ok(TransmutePlan {
            mode: TransmuteMode::FullSoA,
            orig_stride: layout.stride,
            planes,
            field_map,
            hot_field_count: hot_indices.len(),
            cold_field_count: cold_indices.len(),
            hot_weight,
            cold_weight,
        });
    }

    // Hot/Cold Split: pack hot fields into Plane 0, cold fields into Plane 1.
    let (hot_stride, hot_align, hot_offs) = pack_subset_fields(layout, &hot_indices);
    let (cold_stride, cold_align, cold_offs) = pack_subset_fields(layout, &cold_indices);

    // Must strictly reduce hot working-set stride!
    if hot_stride >= layout.stride {
        return Err(EscapeReason::InsufficientHotColdSkew {
            max_hot_weight: max_hot,
            max_cold_weight,
        });
    }

    let planes = vec![
        PlaneLayout { stride: hot_stride, align: hot_align },
        PlaneLayout { stride: cold_stride, align: cold_align },
    ];
    let mut field_map = vec![
        FieldMapping {
            orig_field_idx: 0,
            is_hot: false,
            plane_idx: 0,
            plane_stride: 0,
            new_field_off: 0,
        };
        layout.fields.len()
    ];

    for (&fi, &off) in hot_indices.iter().zip(hot_offs.iter()) {
        field_map[fi] = FieldMapping {
            orig_field_idx: fi,
            is_hot: true,
            plane_idx: 0,
            plane_stride: hot_stride,
            new_field_off: off,
        };
    }
    for (&fi, &off) in cold_indices.iter().zip(cold_offs.iter()) {
        field_map[fi] = FieldMapping {
            orig_field_idx: fi,
            is_hot: false,
            plane_idx: 1,
            plane_stride: cold_stride,
            new_field_off: off,
        };
    }

    Ok(TransmutePlan {
        mode: TransmuteMode::HotColdSplit,
        orig_stride: layout.stride,
        planes,
        field_map,
        hot_field_count: hot_indices.len(),
        cold_field_count: cold_indices.len(),
        hot_weight,
        cold_weight,
    })
}

/// Packs a subset of struct fields sorted by descending alignment for minimal padding.
fn pack_subset_fields(layout: &StructLayoutModel, subset: &[usize]) -> (u32, u32, Vec<u32>) {
    let mut order: Vec<(usize, usize)> = subset.iter().copied().enumerate().collect();
    order.sort_by(|&(_, a), &(_, b)| {
        layout.fields[b]
            .align
            .cmp(&layout.fields[a].align)
            .then_with(|| layout.fields[b].size.cmp(&layout.fields[a].size))
            .then_with(|| a.cmp(&b))
    });
    let mut cursor = 0u32;
    let mut max_align = 1u32;
    let mut offs = vec![0u32; subset.len()];
    for (pos, fi) in order {
        let fd = &layout.fields[fi];
        max_align = max_align.max(fd.align);
        cursor = align_up_u32(cursor, fd.align);
        offs[pos] = cursor;
        cursor += fd.size;
    }
    let stride = align_up_u32(cursor, max_align).max(1);
    (stride, max_align, offs)
}

// ============================================================================
// SSA IR Transmuter (`I-04b`)
// ============================================================================

/// Emits `dst = val * factor` (using `Shl` for power-of-two factors, `Mul` otherwise).
fn emit_mul_const(f: &mut SsaFn, out: &mut Vec<Inst>, val: Val, factor: u64) -> Val {
    if factor == 1 {
        return val;
    }
    let dst = f.new_val(Ty::I64);
    if factor.is_power_of_two() {
        out.push(Inst::IntBinImm {
            dst,
            ty: Ty::I64,
            op: IntBinOp::Shl,
            lhs: val,
            imm: factor.trailing_zeros() as u64,
        });
    } else {
        out.push(Inst::IntBinImm { dst, ty: Ty::I64, op: IntBinOp::Mul, lhs: val, imm: factor });
    }
    dst
}

/// Emits `dst = align_up(val, align)` for a power-of-two `align`.
fn emit_align_up(f: &mut SsaFn, out: &mut Vec<Inst>, val: Val, align: u64) -> Val {
    if align <= 1 {
        return val;
    }
    let add_v = f.new_val(Ty::I64);
    out.push(Inst::IntBinImm {
        dst: add_v,
        ty: Ty::I64,
        op: IntBinOp::Add,
        lhs: val,
        imm: align - 1,
    });
    let aligned = f.new_val(Ty::I64);
    out.push(Inst::IntBinImm {
        dst: aligned,
        ty: Ty::I64,
        op: IntBinOp::And,
        lhs: add_v,
        imm: !(align - 1),
    });
    aligned
}

/// Emits `plane_base + idx * plane_stride`, preferring single-instruction ARM64 `PtrIdx` when
/// `plane_stride` is a power of two in `{1, 2, 4, 8, 16}`.
fn emit_plane_elem_addr(
    f: &mut SsaFn,
    out: &mut Vec<Inst>,
    plane_base: Val,
    idx: Val,
    plane_stride: u32,
) -> Val {
    let s = plane_stride as u64;
    if s.is_power_of_two() && s <= 16 {
        let dst = f.new_val(Ty::Ptr);
        out.push(Inst::PtrIdx {
            dst,
            base: plane_base,
            idx,
            scale: s.trailing_zeros() as u8,
        });
        return dst;
    }
    let scaled = emit_mul_const(f, out, idx, s);
    let dst = f.new_val(Ty::Ptr);
    out.push(Inst::IntBin { dst, ty: Ty::Ptr, op: IntBinOp::Add, lhs: plane_base, rhs: scaled });
    dst
}

/// Applies a verified [`ProvenanceCertificate`] to `f` in-place, rewriting all container loads,
/// stores, pointer induction variables, end bounds, and optional heap allocation byte counts.
///
/// Runs `f.verify()` immediately after transformation and atomically rolls back if verification fails.
pub fn apply_transmutation(f: &mut SsaFn, cert: &ProvenanceCertificate) -> Result<usize, String> {
    // Check that every pointer-IV maps consistently to a single plane (multi-plane pointer IVs
    // bail cleanly before mutating `f`).
    let mut iv_plane: BTreeMap<Val, usize> = BTreeMap::new();
    for acc in &cert.accesses {
        if let AccessKind::PtrIv { iv_phi } = acc.kind {
            let pl = cert.plan.field_map[acc.field_idx].plane_idx;
            if let Some(&prev) = iv_plane.get(&iv_phi) {
                if prev != pl {
                    return Err("pointer IV accesses multiple planes".to_string());
                }
            } else {
                iv_plane.insert(iv_phi, pl);
            }
        }
    }

    let backup = f.clone();
    let base = cert.root.base();
    let len = cert.root.len();

    // Determine the highest plane index actually needed (avoid emitting dead cold-plane setup!).
    let mut max_used_plane = 0usize;
    for acc in &cert.accesses {
        max_used_plane = max_used_plane.max(cert.plan.field_map[acc.field_idx].plane_idx);
    }
    let need_total_bytes = matches!(cert.root, ContainerRoot::HeapAlloc { .. });
    let compute_up_to = if need_total_bytes {
        cert.plan.planes.len()
    } else {
        (max_used_plane + 1).min(cert.plan.planes.len())
    };

    // 1. Emit plane base pointers immediately after both `base` and `len` are defined in the entry
    //    (or allocation) block.
    let (setup_block, setup_after_idx) = match cert.root {
        ContainerRoot::Param { .. } => {
            let entry = &f.blocks[BlockId::ENTRY.index()];
            let pos = entry
                .insts
                .iter()
                .rposition(|i| matches!(i, Inst::Param { .. }))
                .map_or(0, |p| p + 1);
            (BlockId::ENTRY, pos)
        }
        ContainerRoot::HeapAlloc { alloc_block, alloc_inst, .. } => (alloc_block, alloc_inst + 1),
    };

    let mut setup_insts: Vec<Inst> = Vec::new();
    let mut plane_bases: Vec<Val> = vec![base; cert.plan.planes.len()];
    let mut cursor_val: Option<Val> = None;

    for (pi, plane) in cert.plan.planes.iter().take(compute_up_to).enumerate() {
        if pi == 0 {
            plane_bases[0] = base;
            if compute_up_to > 1 || need_total_bytes {
                cursor_val = Some(emit_mul_const(f, &mut setup_insts, len, plane.stride as u64));
            }
        } else {
            let cur = cursor_val.unwrap();
            let aligned = emit_align_up(f, &mut setup_insts, cur, plane.align as u64);
            let pbase = f.new_val(Ty::Ptr);
            setup_insts.push(Inst::IntBin {
                dst: pbase,
                ty: Ty::Ptr,
                op: IntBinOp::Add,
                lhs: base,
                rhs: aligned,
            });
            plane_bases[pi] = pbase;
            if pi + 1 < compute_up_to || need_total_bytes {
                let sz = emit_mul_const(f, &mut setup_insts, len, plane.stride as u64);
                let next_cur = f.new_val(Ty::I64);
                setup_insts.push(Inst::IntBin {
                    dst: next_cur,
                    ty: Ty::I64,
                    op: IntBinOp::Add,
                    lhs: aligned,
                    rhs: sz,
                });
                cursor_val = Some(next_cur);
            }
        }
    }

    // For `HeapAlloc`, emit the total-bytes computation BEFORE the allocation call and update
    // its byte-size argument (`Gpr(0)`), keeping plane bases right after `base` is returned!
    if let ContainerRoot::HeapAlloc { alloc_block, alloc_inst, .. } = cert.root {
        let mut pre_alloc_insts = Vec::new();
        let mut pre_cur: Option<Val> = None;
        for (pi, plane) in cert.plan.planes.iter().enumerate() {
            let sz = emit_mul_const(f, &mut pre_alloc_insts, len, plane.stride as u64);
            pre_cur = Some(if pi == 0 {
                sz
            } else {
                let aligned = emit_align_up(f, &mut pre_alloc_insts, pre_cur.unwrap(), plane.align as u64);
                let next = f.new_val(Ty::I64);
                pre_alloc_insts.push(Inst::IntBin {
                    dst: next,
                    ty: Ty::I64,
                    op: IntBinOp::Add,
                    lhs: aligned,
                    rhs: sz,
                });
                next
            });
        }
        if let Some(total_bytes_val) = pre_cur {
            let mut orig_alloc_size_val: Option<Val> = None;
            {
                let blk = &mut f.blocks[alloc_block.index()];
                if let Inst::Call(ref mut ci) = blk.insts[alloc_inst]
                    && let Some(first_arg) = ci.args.first_mut()
                {
                    orig_alloc_size_val = Some(first_arg.2);
                    first_arg.2 = total_bytes_val;
                }
                let pre_len = pre_alloc_insts.len();
                blk.insts.splice(alloc_inst..alloc_inst, pre_alloc_insts);
                let shifted_after = alloc_inst + pre_len + 1;
                blk.insts.splice(shifted_after..shifted_after, setup_insts);
            }
            // Keep any paired Rust `__rdl_dealloc(base, orig_size, align)` size argument bit-exact!
            if let Some(orig_sz) = orig_alloc_size_val {
                for b in &mut f.blocks {
                    for inst in &mut b.insts {
                        if let Inst::Call(ci) = inst
                            && ci.args.len() >= 2
                            && ci.args[0].2 == base
                            && ci.args[1].2 == orig_sz
                        {
                            ci.args[1].2 = total_bytes_val;
                        }
                    }
                }
            }
        }
    } else if !setup_insts.is_empty() {
        let blk = &mut f.blocks[setup_block.index()];
        blk.insts.splice(setup_after_idx..setup_after_idx, setup_insts);
    }

    // Map old instruction indices (which may have shifted in `setup_block`) to exact access sites.
    // To stay 100% immune to index shifting, we rewrite by scanning blocks in-place using a
    // `(BlockId, orig_inst_idx)` lookup adjusted by any prefix splice in `setup_block`.
    let setup_shift = f.blocks[setup_block.index()].insts.len() - backup.blocks[setup_block.index()].insts.len();
    let adjust_idx = |bid: BlockId, orig_ii: usize| -> usize {
        if bid != setup_block {
            return orig_ii;
        }
        match cert.root {
            ContainerRoot::Param { .. } => {
                if orig_ii >= setup_after_idx {
                    orig_ii + setup_shift
                } else {
                    orig_ii
                }
            }
            ContainerRoot::HeapAlloc { alloc_inst, .. } => {
                if orig_ii > alloc_inst {
                    orig_ii + setup_shift
                } else {
                    orig_ii
                }
            }
        }
    };

    // 2. Rewrite verified pointer IVs (`init`, `step`, and matching `end_ptr`).
    let mut iv_rewritten_plane: BTreeMap<Val, usize> = BTreeMap::new();
    for iv in &cert.ptr_ivs {
        let Some(&pl) = iv_plane.get(&iv.phi_val) else {
            continue;
        };
        let new_stride = cert.plan.planes[pl].stride as u64;
        let new_pbase = plane_bases[pl];
        iv_rewritten_plane.insert(iv.phi_val, pl);

        // Update Phi's init incoming value to `new_pbase`.
        let hdr = &mut f.blocks[iv.header.index()];
        if let Some(phi) = hdr.phis.iter_mut().find(|p| p.dst == iv.phi_val) {
            for (pred_b, val) in &mut phi.args {
                if *pred_b == iv.init_block && *val == iv.init_val {
                    *val = new_pbase;
                }
            }
        }

        // Update step instruction (`p_next = p + orig_stride` -> `p + new_stride`).
        let step_ii = adjust_idx(iv.step_block, iv.step_inst_idx);
        f.blocks[iv.step_block.index()].insts[step_ii] = Inst::IntBinImm {
            dst: iv.step_val,
            ty: Ty::Ptr,
            op: IntBinOp::Add,
            lhs: iv.phi_val,
            imm: new_stride,
        };
    }

    // Rewrite `end_ptr = base + len * orig_stride` for any pointer-IV loop.
    if !iv_rewritten_plane.is_empty() {
        // Use the plane of the first rewritten pointer IV (checked above to be single-plane).
        let target_pl = *iv_rewritten_plane.values().next().unwrap();
        let target_stride = cert.plan.planes[target_pl].stride;
        let target_pbase = plane_bases[target_pl];
        for ep in &cert.end_ptrs {
            let mut repl = Vec::new();
            let new_end = emit_plane_elem_addr(f, &mut repl, target_pbase, ep.len_val, target_stride);
            // Redirect `ep.val` to `new_end` by replacing the defining instruction with a `Copy`.
            repl.push(Inst::Copy { dst: ep.val, ty: Ty::Ptr, src: new_end });
            // Locate `ep.val` by its exact dst in `ep.block` (safe even after earlier splices!).
            let blk = &mut f.blocks[ep.block.index()];
            if let Some(pos) = blk.insts.iter().position(|i| i.dst() == Some(ep.val)) {
                blk.insts.splice(pos..=pos, repl);
            }
        }
    }

    // 3. Rewrite every verified `Load` / `Store` site cleanly!
    // Group accesses by block and process from highest instruction index to lowest so splicing
    // new address-calculation instructions never shifts earlier indices in the same block.
    let mut by_block: BTreeMap<BlockId, Vec<(usize, VerifiedAccess)>> = BTreeMap::new();
    for &acc in &cert.accesses {
        let adj = adjust_idx(acc.block, acc.inst_idx);
        by_block.entry(acc.block).or_default().push((adj, acc));
    }

    let mut rewritten = 0usize;
    for (bid, mut list) in by_block {
        // Re-locate accesses safely if `end_ptrs` spliced into this block earlier.
        list.sort_by(|a, b| b.0.cmp(&a.0));
        // If `end_ptrs` shifted instructions in this block, resolve by matching original instruction
        // count delta; otherwise `adj` is exact.
        let end_ptr_shift = cert
            .end_ptrs
            .iter()
            .filter(|e| e.block == bid && !iv_rewritten_plane.is_empty())
            .count();

        for (mut ii, acc) in list {
            if end_ptr_shift > 0 {
                // Find the exact Load/Store near `ii` if an end_ptr splice occurred in this block.
                let blk_insts = &f.blocks[bid.index()].insts;
                let orig_inst = &backup.blocks[bid.index()].insts[acc.inst_idx];
                if blk_insts.get(ii) != Some(orig_inst)
                    && let Some(found) = blk_insts.iter().position(|x| x == orig_inst)
                {
                    ii = found;
                }
            }

            let fm = cert.plan.field_map[acc.field_idx];
            let pbase = plane_bases[fm.plane_idx];
            let new_off = fm.new_field_off as i32;

            let mut pre_insts: Vec<Inst> = Vec::new();
            let new_ptr = match acc.kind {
                AccessKind::BaseFixed => pbase,
                AccessKind::PtrIv { iv_phi } => iv_phi,
                AccessKind::Indexed { idx } => {
                    emit_plane_elem_addr(f, &mut pre_insts, pbase, idx, fm.plane_stride)
                }
            };

            let blk = &mut f.blocks[bid.index()];
            match &mut blk.insts[ii] {
                Inst::Load { ptr, off, .. } => {
                    *ptr = new_ptr;
                    *off = new_off;
                    rewritten += 1;
                }
                Inst::Store { ptr, off, .. } => {
                    *ptr = new_ptr;
                    *off = new_off;
                    rewritten += 1;
                }
                _ => {
                    *f = backup;
                    return Err("access site mismatch during rewrite".to_string());
                }
            }
            if !pre_insts.is_empty() {
                blk.insts.splice(ii..ii, pre_insts);
            }
        }
    }

    // 4. Prune dead old AoS address-calculation instructions (`elem_ptr`, `idx * orig_stride`).
    prune_dead_pure_insts(f, &cert.derived_addrs);

    // 5. Mandatory SSA IR verification with atomic rollback on any failure.
    if let Err(err) = f.verify() {
        *f = backup;
        return Err(err);
    }

    Ok(rewritten)
}

/// Removes dead pure arithmetic/copy instructions whose outputs have zero remaining uses.
fn prune_dead_pure_insts(f: &mut SsaFn, hint_vals: &[Val]) {
    let _ = hint_vals;
    for _pass in 0..3 {
        let mut use_count = vec![0u32; f.val_ty.len()];
        for b in &f.blocks {
            for phi in &b.phis {
                for &(_, v) in &phi.args {
                    use_count[v.index()] += 1;
                }
            }
            for inst in &b.insts {
                inst.for_each_use(|v| use_count[v.index()] += 1);
            }
            b.term.for_each_use(|v| use_count[v.index()] += 1);
        }
        let mut removed = false;
        for b in &mut f.blocks {
            b.insts.retain(|inst| {
                let is_pure_addr_arith = matches!(
                    inst,
                    Inst::Copy { .. }
                        | Inst::IntBin { .. }
                        | Inst::IntBinImm { .. }
                        | Inst::MAdd { .. }
                        | Inst::PtrIdx { .. }
                );
                if is_pure_addr_arith
                    && let Some(dst) = inst.dst()
                    && use_count[dst.index()] == 0
                {
                    removed = true;
                    return false;
                }
                true
            });
        }
        if !removed {
            break;
        }
    }
}

/// End-to-end single-function convenience entry point: verifies provenance and applies `I-04b`.
pub fn transmute_fn(
    f: &mut SsaFn,
    spec: &ContainerSpec,
    fn_attrs: Option<&[FnAttrs]>,
) -> Result<ProvenanceCertificate, EscapeReason> {
    let cert = verify_container_provenance(f, spec, fn_attrs)?;
    apply_transmutation(f, &cert).map_err(|_| EscapeReason::UnknownDynamicOffset)?;
    Ok(cert)
}

/// Module-level `I-04b` driver ready to hook into `concorde-opt`'s Fat-LTO pipeline.
pub fn transmute_module(
    fns: &mut [Option<SsaFn>],
    specs: &[(usize, ContainerSpec)],
    fn_attrs: Option<&[FnAttrs]>,
) -> TransmuteStats {
    let mut stats = TransmuteStats::default();
    for (fid, spec) in specs {
        let Some(Some(f)) = fns.get_mut(*fid) else {
            continue;
        };
        stats.candidates_checked += 1;
        match verify_container_provenance(f, spec, fn_attrs) {
            Ok(cert) => match apply_transmutation(f, &cert) {
                Ok(n_rw) => {
                    stats.accesses_rewritten += n_rw;
                    match cert.plan.mode {
                        TransmuteMode::HotColdSplit => stats.certified_hot_cold += 1,
                        TransmuteMode::FullSoA => stats.certified_full_soa += 1,
                    }
                }
                Err(_) => {
                    stats.rollbacks += 1;
                }
            },
            Err(_) => {
                stats.rejected += 1;
            }
        }
    }
    stats
}

// ============================================================================
// Wave 132: Whole-Module Closed-World `Vec<T>` Auto-Discovery & `I-04b` Split
// ============================================================================

/// Cached check for `CONCORDE_NO_DATA_TRANSMUTE=1` escape hatch.
#[inline]
pub fn data_transmute_disabled() -> bool {
    static DISABLED: OnceLock<bool> = OnceLock::new();
    *DISABLED.get_or_init(|| {
        std::env::var("CONCORDE_NO_DATA_TRANSMUTE")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes"))
    })
}

/// Minimum element capacity for whole-module `Vec<T>` hot/cold splitting (`>= 64` elements).
const MIN_VEC_SPLIT_CAP: u64 = 64;
/// Maximum element stride considered for automatic `Vec<T>` hot/cold splitting (`<= 4096 B`).
const MAX_VEC_SPLIT_STRIDE: u32 = 4096;

#[derive(Default)]
struct AllocSyms {
    alloc_fids: Vec<u32>,
    dealloc_fids: Vec<u32>,
    alloc_exts: Vec<u32>,
    dealloc_exts: Vec<u32>,
}

impl AllocSyms {
    fn from_module(m: &ModuleBuf) -> Self {
        let mut out = Self::default();
        for (i, name) in m.names.iter().enumerate() {
            let id = i as u32;
            if is_alloc_sym_name(name) {
                out.alloc_fids.push(id);
            } else if is_dealloc_sym_name(name) {
                out.dealloc_fids.push(id);
            }
        }
        for (i, name) in m.imports.iter().enumerate() {
            let id = i as u32;
            if is_alloc_sym_name(name) {
                out.alloc_exts.push(id);
            } else if is_dealloc_sym_name(name) {
                out.dealloc_exts.push(id);
            }
        }
        out
    }

    fn is_empty(&self) -> bool {
        self.alloc_fids.is_empty() && self.alloc_exts.is_empty()
    }

    fn is_alloc(&self, target: CallTarget) -> bool {
        match target {
            CallTarget::Direct(id) => self.alloc_fids.contains(&id),
            CallTarget::Ext(id) => self.alloc_exts.contains(&id),
            CallTarget::Indirect(_) => false,
        }
    }

    fn is_dealloc(&self, target: CallTarget) -> bool {
        match target {
            CallTarget::Direct(id) => self.dealloc_fids.contains(&id),
            CallTarget::Ext(id) => self.dealloc_exts.contains(&id),
            CallTarget::Indirect(_) => false,
        }
    }
}

fn is_alloc_sym_name(name: &str) -> bool {
    let s = name.trim_start_matches('_');
    s == "malloc"
        || name.contains("__rdl_alloc") && !name.contains("dealloc") && !name.contains("realloc")
        || name.contains("__rust_alloc") && !name.contains("dealloc") && !name.contains("realloc")
        || name.contains("__rg_alloc") && !name.contains("dealloc") && !name.contains("realloc")
}

fn is_dealloc_sym_name(name: &str) -> bool {
    let s = name.trim_start_matches('_');
    s == "free"
        || name.contains("__rdl_dealloc")
        || name.contains("__rust_dealloc")
        || name.contains("__rg_dealloc")
}

#[inline]
const fn align_up_u64(val: u64, align: u64) -> u64 {
    let a = if align == 0 { 1 } else { align };
    (val + a - 1) & !(a - 1)
}

/// Identifies functions that are exported, referenced via `GlobalAddr::Func`, or referenced by
/// static relocations (vtables/function pointers), and counts direct callers for every `FuncId`.
fn scan_module_call_exclusivity(fns: &[Option<SsaFn>], m: &ModuleBuf) -> (Vec<bool>, Vec<u32>) {
    let n = fns.len();
    let mut non_exclusive = vec![false; n];
    let mut direct_calls = vec![0u32; n];

    for &(_, fid) in &m.exports {
        if (fid as usize) < n {
            non_exclusive[fid as usize] = true;
        }
    }
    for rel in m.relocs.iter().chain(m.tdata_relocs.iter()) {
        if let RelocTarget::Func(fid) = rel.target
            && (fid.0 as usize) < n
        {
            non_exclusive[fid.0 as usize] = true;
        }
    }

    for (fid, slot) in fns.iter().enumerate() {
        let Some(f) = slot.as_ref() else {
            continue;
        };
        if f.is_exported {
            non_exclusive[fid] = true;
        }
        for b in &f.blocks {
            for inst in &b.insts {
                match inst {
                    Inst::GlobalAddr { kind: GlobalKind::Func(tfid), .. } => {
                        if (*tfid as usize) < n {
                            non_exclusive[*tfid as usize] = true;
                        }
                    }
                    Inst::Call(ci) => {
                        if let CallTarget::Direct(tfid) = ci.target
                            && (tfid as usize) < n
                        {
                            direct_calls[tfid as usize] =
                                direct_calls[tfid as usize].saturating_add(1);
                        }
                    }
                    _ => {}
                }
            }
            if let Terminator::TailCall { target: CallTarget::Direct(tfid), .. } = b.term
                && (tfid as usize) < n
            {
                direct_calls[tfid as usize] = direct_calls[tfid as usize].saturating_add(1);
            }
        }
    }
    (non_exclusive, direct_calls)
}

/// Verifies that `callee` is a trivial `Vec::drop` / `RawVec::drop` wrapper that ONLY reads `cap`
/// (`off=0`) and `ptr` (`off=8`) from its `&mut Vec` parameter `Gpr(0)` and passes `ptr` directly
/// to a known deallocator without touching any element memory.
fn is_trivial_vec_dealloc_fn(
    fns: &[Option<SsaFn>],
    fid: usize,
    alloc_syms: &AllocSyms,
    depth: u8,
) -> bool {
    if depth > 3 {
        return false;
    }
    let Some(Some(f)) = fns.get(fid) else {
        return false;
    };
    let mut param_roots: Vec<Val> = Vec::new();
    for &(reg, _, v) in &f.params {
        if reg == AbiReg::Gpr(0) {
            param_roots.push(v);
        }
    }
    if param_roots.is_empty() {
        return false;
    }
    // Collect copies/bitcasts of param 0 (`&mut Vec`).
    for b in &f.blocks {
        for inst in &b.insts {
            match *inst {
                Inst::Copy { dst, src, .. } | Inst::Bitcast { dst, src, .. }
                    if param_roots.contains(&src) && !param_roots.contains(&dst) =>
                {
                    param_roots.push(dst);
                }
                _ => {}
            }
        }
    }
    for b in &f.blocks {
        for inst in &b.insts {
            match inst {
                Inst::Load { ptr, off, .. } => {
                    if !param_roots.contains(ptr) || !matches!(*off, 0 | 8 | 16) {
                        return false;
                    }
                }
                Inst::Store { .. }
                | Inst::LoadIdx { .. }
                | Inst::StoreIdx { .. }
                | Inst::MemCpy { .. }
                | Inst::VecLoad { .. }
                | Inst::VecStore { .. }
                | Inst::AtomicLoad { .. }
                | Inst::AtomicStore { .. }
                | Inst::AtomicRmw { .. }
                | Inst::AtomicCas { .. } => return false,
                Inst::Call(ci) => {
                    if alloc_syms.is_dealloc(ci.target) {
                        continue;
                    }
                    if let CallTarget::Direct(sub) = ci.target
                        && is_trivial_vec_dealloc_fn(fns, sub as usize, alloc_syms, depth + 1)
                    {
                        continue;
                    }
                    return false;
                }
                _ => {}
            }
        }
        if matches!(b.term, Terminator::TailCall { .. }) {
            return false;
        }
    }
    true
}

/// Identifies local single-purpose `black_box` identity slots in `f`:
/// `SlotStore(tmp, off, src)` + `addr = StackAddr(tmp, off)` + `dst = AtomicLoad(Relaxed, addr)`
/// with no escaping uses of `tmp`. Returns a map `atomic_dst -> stored_src`.
fn collect_local_black_box_passthroughs(f: &SsaFn) -> BTreeMap<Val, Val> {
    let n_slots = f.slots.len();
    let mut stores: Vec<Vec<(u32, Val)>> = vec![Vec::new(); n_slots];
    let mut addrs: Vec<Vec<(Val, u32)>> = vec![Vec::new(); n_slots];
    let mut tainted = vec![false; n_slots];

    for b in &f.blocks {
        for inst in &b.insts {
            match *inst {
                Inst::SlotStore { slot, off, val, .. } => {
                    stores[slot.index()].push((off, val));
                }
                Inst::StackAddr { dst, slot, off } => {
                    if off < 0 {
                        tainted[slot.index()] = true;
                    } else {
                        addrs[slot.index()].push((dst, off as u32));
                    }
                }
                Inst::SlotLoad { slot, .. } => {
                    tainted[slot.index()] = true;
                }
                Inst::SlotCopy { dst_slot, src_slot, .. } => {
                    tainted[dst_slot.index()] = true;
                    tainted[src_slot.index()] = true;
                }
                _ => {}
            }
        }
    }

    // Build reverse map from `StackAddr` result Val to `(slot_idx, off)`.
    let mut addr_owner: BTreeMap<Val, (usize, u32)> = BTreeMap::new();
    for (si, list) in addrs.iter().enumerate() {
        if tainted[si] || list.is_empty() {
            continue;
        }
        for &(v, off) in list {
            addr_owner.insert(v, (si, off));
        }
    }
    if addr_owner.is_empty() {
        return BTreeMap::new();
    }

    // Verify every use of every `StackAddr` for a candidate slot is solely `AtomicLoad(Relaxed)`.
    let mut loads: Vec<(usize, u32, Val)> = Vec::new();
    for b in &f.blocks {
        for phi in &b.phis {
            for &(_, v) in &phi.args {
                if let Some(&(si, _)) = addr_owner.get(&v) {
                    tainted[si] = true;
                }
            }
        }
        for inst in &b.insts {
            if let Inst::AtomicLoad { dst, ord: crate::ir::AtomicOrd::Relaxed, ptr, .. } = *inst
                && let Some(&(si, off)) = addr_owner.get(&ptr)
            {
                loads.push((si, off, dst));
                continue;
            }
            inst.for_each_use(|v| {
                if let Some(&(si, _)) = addr_owner.get(&v) {
                    tainted[si] = true;
                }
            });
        }
        b.term.for_each_use(|v| {
            if let Some(&(si, _)) = addr_owner.get(&v) {
                tainted[si] = true;
            }
        });
    }

    let mut out = BTreeMap::new();
    for (si, off, dst) in loads {
        if tainted[si] {
            continue;
        }
        let matching: Vec<Val> =
            stores[si].iter().filter(|&&(o, _)| o == off).map(|&(_, v)| v).collect();
        if matching.len() == 1 {
            out.insert(dst, matching[0]);
        }
    }
    out
}

/// Checks whether a `grow_one` cold block `grow_bb` is mathematically unreachable because its sole
/// predecessor guards `len != cap` inside a `0..N` counted loop where `N <= cap` and `len` starts
/// at `0` before the loop and increments by `+1` once per iteration (supports BOTH top-tested
/// `SlotLoad(slot, 16)` loops AND bottom-tested rotated loops with SROA-promoted `len` `Phi`!).
/// Returns `(guard_bb, promoted_len_next_opt)`.
#[allow(clippy::too_many_arguments)]
fn is_provably_dead_grow_block(
    f: &SsaFn,
    dom: &DomTree,
    preds: &[Vec<BlockId>],
    slot: SlotId,
    cap: u64,
    cap_off: u32,
    len_off: u32,
    init_block: BlockId,
    grow_bb: BlockId,
    consts: &[Option<u64>],
) -> Option<(BlockId, Option<Val>)> {
    if grow_bb.index() == 0 || preds[grow_bb.index()].len() != 1 {
        return None;
    }
    let guard_bb = preds[grow_bb.index()][0];
    let guard_term = &f.blocks[guard_bb.index()].term;
    let (lhs_v, rhs_opt, ok_bb) = match *guard_term {
        Terminator::BrICmp { op: ICmpOp::Ne, lhs, rhs, then_bb, else_bb, .. }
            if else_bb == grow_bb =>
        {
            (lhs, Some(rhs), then_bb)
        }
        Terminator::BrICmp { op: ICmpOp::Eq, lhs, rhs, then_bb, else_bb, .. }
            if then_bb == grow_bb =>
        {
            (lhs, Some(rhs), else_bb)
        }
        Terminator::BrICmpImm { op: ICmpOp::Ne, lhs, imm, then_bb, else_bb, .. }
            if else_bb == grow_bb && imm == cap =>
        {
            (lhs, None, then_bb)
        }
        Terminator::BrICmpImm { op: ICmpOp::Eq, lhs, imm, then_bb, else_bb, .. }
            if then_bb == grow_bb && imm == cap =>
        {
            (lhs, None, else_bb)
        }
        _ => return None,
    };

    let is_slot_load_in = |bid: BlockId, v: Val, expected_off: u32| -> bool {
        f.blocks[bid.index()].insts.iter().any(|inst| {
            matches!(
                *inst,
                Inst::SlotLoad { dst, slot: s, off, .. }
                    if dst == v && s == slot && off == expected_off
            )
        })
    };
    let is_cap_val = |v: Val| -> bool {
        is_slot_load_in(guard_bb, v, cap_off)
            || is_slot_load_in(init_block, v, cap_off)
            || consts.get(v.index()).copied().flatten() == Some(cap)
    };

    // Pattern A: top-tested loop with `SlotLoad(slot, len_off)` + `cap` (either `SlotLoad(slot, cap_off)` or imm).
    let slot_len_opt = match rhs_opt {
        None if is_slot_load_in(guard_bb, lhs_v, len_off) => Some(lhs_v),
        Some(rhs_v) if is_slot_load_in(guard_bb, lhs_v, len_off) && is_cap_val(rhs_v) => Some(lhs_v),
        Some(rhs_v) if is_slot_load_in(guard_bb, rhs_v, len_off) && is_cap_val(lhs_v) => Some(rhs_v),
        _ => None,
    };

    if let Some(len_load) = slot_len_opt {
        let mut saw_init_zero = false;
        let mut saw_ok_inc = false;
        let mut bad_store = false;
        for (bi, b) in f.blocks.iter().enumerate() {
            let bid = BlockId(bi as u32);
            for inst in &b.insts {
                if let Inst::SlotStore { slot: s, off, val, .. } = *inst
                    && s == slot
                    && off == len_off
                {
                    if bid == init_block && consts[val.index()] == Some(0) {
                        saw_init_zero = true;
                    } else if bid == ok_bb && is_add_one(b, val, len_load, consts) {
                        saw_ok_inc = true;
                    } else {
                        bad_store = true;
                    }
                }
            }
        }
        if saw_init_zero
            && saw_ok_inc
            && !bad_store
            && guard_bb.index() != 0
            && preds[guard_bb.index()].len() == 1
        {
            let hdr = preds[guard_bb.index()][0];
            if dom.dominates(init_block, hdr)
                && f.blocks[ok_bb.index()].term == Terminator::Jump(hdr)
            {
                let hdr_bound = match f.blocks[hdr.index()].term {
                    Terminator::BrICmpImm { op: ICmpOp::ULt, lhs, imm, then_bb, .. }
                        if then_bb == guard_bb =>
                    {
                        Some((lhs, imm))
                    }
                    Terminator::BrICmp { op: ICmpOp::ULt, lhs, rhs, then_bb, .. }
                        if then_bb == guard_bb && consts[rhs.index()].is_some() =>
                    {
                        Some((lhs, consts[rhs.index()].unwrap()))
                    }
                    _ => None,
                };
                if let Some((iv_val, bound)) = hdr_bound
                    && bound <= cap
                    && f.blocks[hdr.index()].phis.iter().any(|p| {
                        p.dst == iv_val
                            && p.args.len() == 2
                            && p.args
                                .iter()
                                .any(|&(pb, pv)| pb == init_block && consts[pv.index()] == Some(0))
                            && p.args.iter().any(|&(pb, pv)| {
                                pb == ok_bb && is_add_one(&f.blocks[ok_bb.index()], pv, iv_val, consts)
                            })
                    })
                {
                    return Some((guard_bb, None));
                }
            }
        }
    }

    // Pattern B: bottom-tested rotated `Vec::push` loop where `guard_bb` IS the loop header
    // (`preds[guard_bb] == [pre_bb, ok_bb]`), `len_v` is a `Phi [pre_bb: 0, ok_bb: len_v + 1]`,
    // and `ok_bb` branches back to `guard_bb` only while a parallel `0..bound` IV has `iv_next < bound <= cap`.
    if preds[guard_bb.index()].len() != 2 || !preds[guard_bb.index()].contains(&ok_bb) {
        return None;
    }
    let pre_bb = preds[guard_bb.index()].iter().copied().find(|&p| p != ok_bb)?;
    if !dom.dominates(init_block, pre_bb) {
        return None;
    }
    let len_phi_v = match rhs_opt {
        None => lhs_v,
        Some(rhs_v) if is_cap_val(rhs_v) => lhs_v,
        Some(rhs_v) if is_cap_val(lhs_v) => rhs_v,
        Some(_) => return None,
    };
    let ok_blk = &f.blocks[ok_bb.index()];
    let find_zero_to_inc_phi = |phi_v: Val| -> Option<Val> {
        let p = f.blocks[guard_bb.index()].phis.iter().find(|p| p.dst == phi_v)?;
        if p.args.len() != 2 {
            return None;
        }
        let has_zero = p
            .args
            .iter()
            .any(|&(pb, pv)| pb == pre_bb && consts.get(pv.index()).copied().flatten() == Some(0));
        let back_v = p.args.iter().find(|&&(pb, _)| pb == ok_bb).map(|&(_, pv)| pv)?;
        (has_zero && is_add_one(ok_blk, back_v, phi_v, consts)).then_some(back_v)
    };
    let len_next = find_zero_to_inc_phi(len_phi_v)?;

    // Verify `ok_bb` backedge to `guard_bb` proves `iv_next < bound <= cap` for a parallel `0..` IV.
    let latch_iv_and_bound: Option<(Val, u64)> = match ok_blk.term {
        Terminator::BrICmpImm { op: ICmpOp::ULt | ICmpOp::Ne, lhs, imm, then_bb, else_bb, .. }
            if then_bb == guard_bb && else_bb != guard_bb && imm > 0 =>
        {
            Some((lhs, imm))
        }
        Terminator::BrICmpImm { op: ICmpOp::UGe | ICmpOp::Eq, lhs, imm, then_bb, else_bb, .. }
            if else_bb == guard_bb && then_bb != guard_bb && imm > 0 =>
        {
            Some((lhs, imm))
        }
        Terminator::BrICmp { op: ICmpOp::ULt | ICmpOp::Ne, lhs, rhs, then_bb, else_bb, .. }
            if then_bb == guard_bb && else_bb != guard_bb =>
        {
            consts.get(rhs.index()).copied().flatten().filter(|&b| b > 0).map(|b| (lhs, b))
        }
        Terminator::BrICmpImm { op: ICmpOp::Eq, lhs, imm: 0, then_bb, else_bb, .. }
            if then_bb == guard_bb && else_bb != guard_bb =>
        {
            // Power-of-two strength-reduced guard: `(iv_next & !(2^k - 1)) == 0` <=> `iv_next < 2^k`.
            ok_blk.insts.iter().find_map(|inst| {
                if let Inst::IntBinImm { dst, op: IntBinOp::And, lhs: iv_next, imm: mask, .. } = *inst
                    && dst == lhs
                    && mask != 0
                    && mask != u64::MAX
                {
                    let bound = (!mask).wrapping_add(1);
                    (bound >= 2 && bound.is_power_of_two()).then_some((iv_next, bound))
                } else {
                    None
                }
            })
        }
        Terminator::BrICmpImm { op: ICmpOp::Ne, lhs, imm: 0, then_bb, else_bb, .. }
            if else_bb == guard_bb && then_bb != guard_bb =>
        {
            ok_blk.insts.iter().find_map(|inst| {
                if let Inst::IntBinImm { dst, op: IntBinOp::And, lhs: iv_next, imm: mask, .. } = *inst
                    && dst == lhs
                    && mask != 0
                    && mask != u64::MAX
                {
                    let bound = (!mask).wrapping_add(1);
                    (bound >= 2 && bound.is_power_of_two()).then_some((iv_next, bound))
                } else {
                    None
                }
            })
        }
        _ => None,
    };
    let (latch_iv_next, bound) = latch_iv_and_bound?;
    if bound > cap {
        return None;
    }
    let latch_ok = f.blocks[guard_bb.index()]
        .phis
        .iter()
        .any(|p| find_zero_to_inc_phi(p.dst) == Some(latch_iv_next));
    if !latch_ok {
        return None;
    }
    Some((guard_bb, Some(len_next)))
}

fn is_add_one(b: &Block, dst_val: Val, base_val: Val, consts: &[Option<u64>]) -> bool {
    b.insts.iter().any(|inst| match *inst {
        Inst::IntBinImm { dst, op: IntBinOp::Add, lhs, imm: 1, .. }
            if dst == dst_val && lhs == base_val =>
        {
            true
        }
        Inst::IntBin { dst, op: IntBinOp::Add, lhs, rhs, .. } if dst == dst_val => {
            (lhs == base_val && consts[rhs.index()] == Some(1))
                || (rhs == base_val && consts[lhs.index()] == Some(1))
        }
        _ => false,
    })
}

/// Verified element memory access inside either the owner function or one of its closed-world callees.
#[derive(Clone, Copy, Debug)]
enum VecElemAccessKind {
    Indexed { idx: Val },
    ConstElem { elem_idx: u64 },
    PtrIv { iv_phi: Val },
    BaseElem0,
}

#[derive(Clone, Copy, Debug)]
enum VecAccessOp {
    Load { off: u32, size: u32 },
    Store { off: u32, size: u32 },
    MemCpyDst { off: u32, len: u32 },
}

#[derive(Clone, Copy, Debug)]
struct VecAccessRecord {
    fn_idx: usize,
    block: BlockId,
    inst_idx: usize,
    kind: VecElemAccessKind,
    op: VecAccessOp,
    /// True for one-time initialization stores inside the owner's init block/loop.
    is_init_store: bool,
    /// Loop-weighted dynamic access weight (for callees, multiplied by caller callsite weights).
    weight: u64,
}

impl VecAccessRecord {
    #[inline]
    fn byte_range(&self) -> (u32, u32) {
        match self.op {
            VecAccessOp::Load { off, size } | VecAccessOp::Store { off, size } => (off, off + size),
            VecAccessOp::MemCpyDst { off, len } => (off, off + len),
        }
    }

    #[inline]
    fn is_memcpy(&self) -> bool {
        matches!(self.op, VecAccessOp::MemCpyDst { .. })
    }
}

/// Verified pointer provenance inside a closed-world callee or owner function for whole-module `Vec`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VecPtrOrigin {
    Base,
    ConstElemOff { elem_idx: u64, field_off: i64 },
    ElemAddr { idx: Val, field_off: i64 },
    PtrIv { iv_phi: Val, field_off: i64 },
    PtrIvStep { iv_phi: Val },
    /// `Bitcast(I64, ptr)` — allowed ONLY for `Direct(callee)` arg0 or loop-bound `BrICmp`!
    IntCastOfBase,
    IntCastOfPtrIv { iv_phi: Val },
    IntCastOfEndPtr,
}

impl VecPtrOrigin {
    fn add_const_off(self, delta: i64, stride: u64) -> Option<Self> {
        match self {
            VecPtrOrigin::Base => {
                if delta >= 0 && (delta as u64) >= stride {
                    let du = delta as u64;
                    Some(VecPtrOrigin::ConstElemOff {
                        elem_idx: du / stride,
                        field_off: (du % stride) as i64,
                    })
                } else {
                    Some(VecPtrOrigin::ConstElemOff { elem_idx: 0, field_off: delta })
                }
            }
            VecPtrOrigin::ConstElemOff { elem_idx, field_off } => {
                let total = field_off.checked_add(delta)?;
                if total >= 0 && (total as u64) >= stride {
                    let tu = total as u64;
                    Some(VecPtrOrigin::ConstElemOff {
                        elem_idx: elem_idx.checked_add(tu / stride)?,
                        field_off: (tu % stride) as i64,
                    })
                } else {
                    Some(VecPtrOrigin::ConstElemOff { elem_idx, field_off: total })
                }
            }
            VecPtrOrigin::ElemAddr { idx, field_off } => {
                Some(VecPtrOrigin::ElemAddr { idx, field_off: field_off.checked_add(delta)? })
            }
            VecPtrOrigin::PtrIv { iv_phi, field_off } => {
                Some(VecPtrOrigin::PtrIv { iv_phi, field_off: field_off.checked_add(delta)? })
            }
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct VecPtrIvInfo {
    fn_idx: usize,
    header: BlockId,
    phi_val: Val,
    init_block: BlockId,
    init_val: Val,
    step_block: BlockId,
    step_inst_idx: usize,
    step_val: Val,
}

#[derive(Clone, Copy, Debug)]
struct VecEndPtrInfo {
    fn_idx: usize,
    block: BlockId,
    val: Val,
    base_ptr: Val,
    len_val: Option<Val>,
    const_elems: u64,
}

#[derive(Clone, Copy, Debug)]
enum OwnerContainerRoot {
    VecSlot(SlotId),
    BoxSliceSlot(SlotId),
    DirectAlloc(Val),
}

struct OwnerRootInfo {
    ptr_init_val: Val,
    init_block: BlockId,
    cap: u64,
    alloc_bytes: u64,
    stride: u32,
    ptr_loads: Vec<(BlockId, Val)>,
    len_loads: Vec<Val>,
    dead_grow_guards: Vec<(BlockId, BlockId)>,
    vec_slot: Option<(SlotId, u32)>,
    box_slot: Option<SlotId>,
}

/// Atomic byte region discovered across all verified accesses of a closed-world `Vec<T>`.
#[derive(Clone, Copy, Debug)]
struct ByteRegion {
    orig_off: u32,
    size: u32,
    align: u32,
    is_memcpy_blob: bool,
    hot_weight: u64,
}

/// Verified split plan for a closed-world `Vec<T>` (`Plane 0 = hot`, `Plane 1 = cold`).
#[derive(Clone, Debug)]
struct VecSplitPlan {
    hot_stride: u32,
    cold_stride: u32,
    cold_base_off: u64,
    regions: Vec<ByteRegion>,
    /// For each region `r`: `(is_hot, new_off_in_plane)`.
    region_map: Vec<(bool, u32)>,
}

impl VecSplitPlan {
    /// Maps an original element byte access `(off, size)` to `(is_hot_plane, new_plane_off)`.
    fn map_access(&self, off: u32, size: u32) -> Option<(bool, u32)> {
        for (ri, r) in self.regions.iter().enumerate() {
            if off >= r.orig_off && off + size <= r.orig_off + r.size {
                let (is_hot, base_new) = self.region_map[ri];
                return Some((is_hot, base_new + (off - r.orig_off)));
            }
        }
        None
    }

    /// Coalesces `[0..orig_stride)` into minimal contiguous `(orig_off, len, is_hot, plane_off)`
    /// runs so a whole-element init `MemCpy(elem, src, stride)` splits cleanly across hot/cold planes.
    fn whole_elem_memcpy_runs(&self) -> Vec<(u32, u32, bool, u32)> {
        let mut runs: Vec<(u32, u32, bool, u32)> = Vec::new();
        for (ri, r) in self.regions.iter().enumerate() {
            let (is_hot, new_off) = self.region_map[ri];
            if let Some(last) = runs.last_mut()
                && last.2 == is_hot
                && last.0 + last.1 == r.orig_off
                && last.3 + last.1 == new_off
            {
                last.1 += r.size;
            } else {
                runs.push((r.orig_off, r.size, is_hot, new_off));
            }
        }
        runs
    }
}

/// Analyzes a single closed-world callee `callee_fid` receiving `(base: Gpr(0), len: Gpr(1))` and
/// verifies every use of `base` and all derived pointers, appending verified accesses/IVs/end-ptrs.
#[allow(clippy::too_many_arguments)]
fn analyze_closed_world_vec_callee(
    f: &SsaFn,
    fn_idx: usize,
    stride: u32,
    cap: u64,
    caller_weight: u64,
    accesses_out: &mut Vec<VecAccessRecord>,
    ivs_out: &mut Vec<VecPtrIvInfo>,
    ends_out: &mut Vec<VecEndPtrInfo>,
) -> bool {
    let mut base_param: Option<Val> = None;
    let mut len_param: Option<Val> = None;
    for &(reg, _, v) in &f.params {
        if reg == AbiReg::Gpr(0) {
            base_param = Some(v);
        } else if reg == AbiReg::Gpr(1) {
            len_param = Some(v);
        }
    }
    let (Some(base_p), Some(len_p)) = (base_param, len_param) else {
        return false;
    };

    let (dom, block_weights) = compute_block_weights(f);
    let stride_u64 = stride as u64;
    let stride_i64 = stride as i64;
    let (consts, scaled) = collect_constants_and_scaled_indices(f, &dom, stride_u64);

    let n_vals = f.val_ty.len();
    let mut origins: Vec<Option<VecPtrOrigin>> = vec![None; n_vals];
    origins[base_p.index()] = Some(if f.val_ty[base_p.index()] == Ty::Ptr {
        VecPtrOrigin::Base
    } else {
        VecPtrOrigin::IntCastOfBase
    });

    let mut local_ivs: Vec<VecPtrIvInfo> = Vec::new();
    let mut local_ends: Vec<VecEndPtrInfo> = Vec::new();

    for _iter in 0..8 {
        let mut changed = false;
        for &bid in &dom.rpo {
            let b = &f.blocks[bid.index()];
            for phi in &b.phis {
                let any_derived = phi.args.iter().any(|&(_, v)| origins[v.index()].is_some());
                if !any_derived || origins[phi.dst.index()].is_some() {
                    continue;
                }
                if let Some(iv) = match_vec_ptr_iv_phi(f, fn_idx, bid, phi, &origins, &consts, stride_i64) {
                    origins[phi.dst.index()] =
                        Some(VecPtrOrigin::PtrIv { iv_phi: phi.dst, field_off: 0 });
                    origins[iv.step_val.index()] =
                        Some(VecPtrOrigin::PtrIvStep { iv_phi: phi.dst });
                    local_ivs.push(iv);
                    changed = true;
                } else {
                    return false;
                }
            }

            for inst in &b.insts {
                let Some(dst) = inst.dst() else { continue };
                if origins[dst.index()].is_some() {
                    continue;
                }
                let new_o = match *inst {
                    Inst::Copy { src, .. } => origins[src.index()],
                    Inst::Bitcast { dst_ty, src, .. } if origins[src.index()].is_some() => {
                        match (origins[src.index()].unwrap(), dst_ty) {
                            (VecPtrOrigin::IntCastOfBase, Ty::Ptr) => Some(VecPtrOrigin::Base),
                            (VecPtrOrigin::Base, Ty::Ptr) => Some(VecPtrOrigin::Base),
                            (VecPtrOrigin::Base, Ty::I64) => Some(VecPtrOrigin::IntCastOfBase),
                            (VecPtrOrigin::PtrIv { iv_phi, field_off: 0 }, Ty::I64) => {
                                Some(VecPtrOrigin::IntCastOfPtrIv { iv_phi })
                            }
                            (VecPtrOrigin::ElemAddr { idx, field_off: 0 }, Ty::I64)
                                if idx == len_p =>
                            {
                                Some(VecPtrOrigin::IntCastOfEndPtr)
                            }
                            _ => return false,
                        }
                    }
                    Inst::IntBinImm { ty: Ty::Ptr, op: IntBinOp::Add, lhs, imm, .. }
                        if origins[lhs.index()].is_some() =>
                    {
                        let o = origins[lhs.index()].unwrap();
                        if o == VecPtrOrigin::Base && imm == cap.saturating_mul(stride_u64) {
                            local_ends.push(VecEndPtrInfo {
                                fn_idx,
                                block: bid,
                                val: dst,
                                base_ptr: lhs,
                                len_val: None,
                                const_elems: cap,
                            });
                            Some(VecPtrOrigin::ConstElemOff { elem_idx: cap, field_off: 0 })
                        } else {
                            let Some(next) = o.add_const_off(imm as i64, stride_u64) else {
                                return false;
                            };
                            Some(next)
                        }
                    }
                    Inst::IntBin { ty: Ty::Ptr, op: IntBinOp::Add, lhs, rhs, .. } => {
                        let (ptr_v, off_v) = if origins[lhs.index()].is_some() {
                            (lhs, rhs)
                        } else if origins[rhs.index()].is_some() {
                            (rhs, lhs)
                        } else {
                            continue;
                        };
                        if origins[off_v.index()].is_some() {
                            return false;
                        }
                        let o = origins[ptr_v.index()].unwrap();
                        if let Some(c) = consts[off_v.index()] {
                            if o == VecPtrOrigin::Base && c == cap.saturating_mul(stride_u64) {
                                local_ends.push(VecEndPtrInfo {
                                    fn_idx,
                                    block: bid,
                                    val: dst,
                                    base_ptr: ptr_v,
                                    len_val: None,
                                    const_elems: cap,
                                });
                                Some(VecPtrOrigin::ConstElemOff { elem_idx: cap, field_off: 0 })
                            } else {
                                let Some(next) = o.add_const_off(c as i64, stride_u64) else {
                                    return false;
                                };
                                Some(next)
                            }
                        } else if let Some(sc) = scaled[off_v.index()]
                            && sc.scale == stride_u64
                        {
                            match o {
                                VecPtrOrigin::Base => {
                                    if sc.idx == len_p {
                                        local_ends.push(VecEndPtrInfo {
                                            fn_idx,
                                            block: bid,
                                            val: dst,
                                            base_ptr: ptr_v,
                                            len_val: Some(len_p),
                                            const_elems: 0,
                                        });
                                    }
                                    Some(VecPtrOrigin::ElemAddr { idx: sc.idx, field_off: 0 })
                                }
                                _ => return false,
                            }
                        } else {
                            return false;
                        }
                    }
                    Inst::PtrIdx { base, idx, scale, .. } if origins[base.index()].is_some() => {
                        if origins[idx.index()].is_some() {
                            return false;
                        }
                        let o = origins[base.index()].unwrap();
                        if let Some(c) = consts[idx.index()]
                            && scale < 64
                        {
                            let delta = c.wrapping_shl(scale as u32);
                            if o == VecPtrOrigin::Base && delta == cap.saturating_mul(stride_u64) {
                                local_ends.push(VecEndPtrInfo {
                                    fn_idx,
                                    block: bid,
                                    val: dst,
                                    base_ptr: base,
                                    len_val: None,
                                    const_elems: cap,
                                });
                                Some(VecPtrOrigin::ConstElemOff { elem_idx: cap, field_off: 0 })
                            } else {
                                let Some(next) = o.add_const_off(delta as i64, stride_u64) else {
                                    return false;
                                };
                                Some(next)
                            }
                        } else if o == VecPtrOrigin::Base
                            && scale == 0
                            && let Some(sc) = scaled[idx.index()]
                            && sc.scale == stride_u64
                        {
                            if sc.idx == len_p {
                                local_ends.push(VecEndPtrInfo {
                                    fn_idx,
                                    block: bid,
                                    val: dst,
                                    base_ptr: base,
                                    len_val: Some(len_p),
                                    const_elems: 0,
                                });
                            }
                            Some(VecPtrOrigin::ElemAddr { idx: sc.idx, field_off: 0 })
                        } else if o == VecPtrOrigin::Base
                            && scale < 64
                            && (1u64 << scale) == stride_u64
                        {
                            if idx == len_p {
                                local_ends.push(VecEndPtrInfo {
                                    fn_idx,
                                    block: bid,
                                    val: dst,
                                    base_ptr: base,
                                    len_val: Some(len_p),
                                    const_elems: 0,
                                });
                            }
                            Some(VecPtrOrigin::ElemAddr { idx, field_off: 0 })
                        } else {
                            return false;
                        }
                    }
                    _ => None,
                };
                if let Some(o) = new_o {
                    origins[dst.index()] = Some(o);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    let is_derived = |v: Val| origins.get(v.index()).copied().flatten().is_some();
    let is_end = |v: Val| {
        local_ends.iter().any(|e| e.val == v)
            || matches!(origins[v.index()], Some(VecPtrOrigin::IntCastOfEndPtr))
    };

    for &bid in &dom.rpo {
        let b = &f.blocks[bid.index()];
        let w = block_weights[bid.index()].saturating_mul(caller_weight.max(1));
        for (ii, inst) in b.insts.iter().enumerate() {
            match *inst {
                Inst::Load { ty, ptr, off, .. } if is_derived(ptr) => {
                    let Some((kind, foff)) =
                        resolve_vec_access_origin(origins[ptr.index()].unwrap(), off as i64, stride_u64, cap)
                    else {
                        return false;
                    };
                    if foff + ty.bytes() > stride {
                        return false;
                    }
                    accesses_out.push(VecAccessRecord {
                        fn_idx,
                        block: bid,
                        inst_idx: ii,
                        kind,
                        op: VecAccessOp::Load { off: foff, size: ty.bytes() },
                        is_init_store: false,
                        weight: w,
                    });
                }
                Inst::Store { ty, ptr, off, val } => {
                    if is_derived(val) {
                        return false;
                    }
                    if is_derived(ptr) {
                        let Some((kind, foff)) = resolve_vec_access_origin(
                            origins[ptr.index()].unwrap(),
                            off as i64,
                            stride_u64,
                            cap,
                        ) else {
                            return false;
                        };
                        if foff + ty.bytes() > stride {
                            return false;
                        }
                        accesses_out.push(VecAccessRecord {
                            fn_idx,
                            block: bid,
                            inst_idx: ii,
                            kind,
                            op: VecAccessOp::Store { off: foff, size: ty.bytes() },
                            is_init_store: false,
                            weight: w,
                        });
                    }
                }
                Inst::ICmp { op, lhs, rhs, .. } if is_derived(lhs) || is_derived(rhs) => {
                    if !is_sound_vec_ptr_cmp(op, lhs, rhs, &origins, &consts, is_end) {
                        return false;
                    }
                }
                Inst::ICmpImm { op, lhs, imm, .. } if is_derived(lhs) => {
                    if !(matches!(op, ICmpOp::Eq | ICmpOp::Ne)
                        && imm == 0
                        && matches!(
                            origins[lhs.index()],
                            Some(VecPtrOrigin::Base | VecPtrOrigin::IntCastOfBase)
                        ))
                    {
                        return false;
                    }
                }
                Inst::LoadIdx { ty, base, idx, scale, .. } if is_derived(base) || is_derived(idx) => {
                    if is_derived(idx) || scale != 0 {
                        return false;
                    }
                    let Some(sc) = scaled[idx.index()] else {
                        return false;
                    };
                    if sc.scale != stride_u64 {
                        return false;
                    }
                    let foff = match origins[base.index()].unwrap() {
                        VecPtrOrigin::Base => 0u32,
                        VecPtrOrigin::ConstElemOff { elem_idx: 0, field_off } if field_off >= 0 => {
                            field_off as u32
                        }
                        _ => return false,
                    };
                    if foff + ty.bytes() > stride {
                        return false;
                    }
                    accesses_out.push(VecAccessRecord {
                        fn_idx,
                        block: bid,
                        inst_idx: ii,
                        kind: VecElemAccessKind::Indexed { idx: sc.idx },
                        op: VecAccessOp::Load { off: foff, size: ty.bytes() },
                        is_init_store: false,
                        weight: w,
                    });
                }
                Inst::StoreIdx { ty, base, idx, scale, val }
                    if is_derived(base) || is_derived(idx) || is_derived(val) =>
                {
                    if is_derived(idx) || is_derived(val) || scale != 0 {
                        return false;
                    }
                    let Some(sc) = scaled[idx.index()] else {
                        return false;
                    };
                    if sc.scale != stride_u64 {
                        return false;
                    }
                    let foff = match origins[base.index()].unwrap() {
                        VecPtrOrigin::Base => 0u32,
                        VecPtrOrigin::ConstElemOff { elem_idx: 0, field_off } if field_off >= 0 => {
                            field_off as u32
                        }
                        _ => return false,
                    };
                    if foff + ty.bytes() > stride {
                        return false;
                    }
                    accesses_out.push(VecAccessRecord {
                        fn_idx,
                        block: bid,
                        inst_idx: ii,
                        kind: VecElemAccessKind::Indexed { idx: sc.idx },
                        op: VecAccessOp::Store { off: foff, size: ty.bytes() },
                        is_init_store: false,
                        weight: w,
                    });
                }
                Inst::Copy { .. }
                | Inst::Bitcast { .. }
                | Inst::IntBin { .. }
                | Inst::IntBinImm { .. }
                | Inst::PtrIdx { .. }
                | Inst::Prefetch { .. } => {
                    let mut uses = false;
                    inst.for_each_use(|u| {
                        if is_derived(u) {
                            uses = true;
                        }
                    });
                    if uses && !matches!(inst, Inst::Prefetch { .. }) && !inst.dst().is_some_and(is_derived)
                    {
                        return false;
                    }
                }
                _ => {
                    let mut uses = false;
                    inst.for_each_use(|u| {
                        if is_derived(u) {
                            uses = true;
                        }
                    });
                    if uses {
                        return false;
                    }
                }
            }
        }
        match &b.term {
            Terminator::BrICmp { op, lhs, rhs, .. } if is_derived(*lhs) || is_derived(*rhs) => {
                if !is_sound_vec_ptr_cmp(*op, *lhs, *rhs, &origins, &consts, is_end) {
                    return false;
                }
            }
            Terminator::BrICmpImm { op, lhs, imm, .. } if is_derived(*lhs) => {
                if !(matches!(op, ICmpOp::Eq | ICmpOp::Ne)
                    && *imm == 0
                    && matches!(
                        origins[lhs.index()],
                        Some(VecPtrOrigin::Base | VecPtrOrigin::IntCastOfBase)
                    ))
                {
                    return false;
                }
            }
            _ => {
                let mut leaks = false;
                b.term.for_each_use(|u| {
                    if is_derived(u) {
                        leaks = true;
                    }
                });
                if leaks {
                    return false;
                }
            }
        }
    }

    ivs_out.extend(local_ivs);
    ends_out.extend(local_ends);
    true
}

fn match_vec_ptr_iv_phi(
    f: &SsaFn,
    fn_idx: usize,
    header: BlockId,
    phi: &Phi,
    origins: &[Option<VecPtrOrigin>],
    consts: &[Option<u64>],
    orig_stride: i64,
) -> Option<VecPtrIvInfo> {
    if phi.ty != Ty::Ptr || phi.args.len() < 2 {
        return None;
    }
    // Find the unique `Base` init incoming edge; ALL other incoming edges must carry the same `step_val`
    // (`phi.dst + orig_stride`, e.g. `scan_hot`'s `bb2` & `bb3` both feeding `v16` back to `bb1`!).
    let mut init_edge: Option<(BlockId, Val)> = None;
    let mut step_val: Option<Val> = None;
    for &(pb, pv) in &phi.args {
        if origins[pv.index()] == Some(VecPtrOrigin::Base) {
            if init_edge.is_some() {
                return None;
            }
            init_edge = Some((pb, pv));
        } else if let Some(prev) = step_val {
            if prev != pv {
                return None;
            }
        } else {
            step_val = Some(pv);
        }
    }
    let ((init_block, init_val), step_v) = (init_edge?, step_val?);

    // Find defining instruction of `step_v` across the function and verify `step_v == phi.dst + orig_stride`.
    for (bi, b) in f.blocks.iter().enumerate() {
        for (ii, inst) in b.insts.iter().enumerate() {
            let is_match = match *inst {
                Inst::IntBinImm { dst, ty: Ty::Ptr, op: IntBinOp::Add, lhs, imm }
                    if dst == step_v && lhs == phi.dst && imm as i64 == orig_stride =>
                {
                    true
                }
                Inst::IntBin { dst, ty: Ty::Ptr, op: IntBinOp::Add, lhs, rhs }
                    if dst == step_v =>
                {
                    (lhs == phi.dst && consts[rhs.index()].is_some_and(|c| c as i64 == orig_stride))
                        || (rhs == phi.dst
                            && consts[lhs.index()].is_some_and(|c| c as i64 == orig_stride))
                }
                _ => false,
            };
            if is_match {
                return Some(VecPtrIvInfo {
                    fn_idx,
                    header,
                    phi_val: phi.dst,
                    init_block,
                    init_val,
                    step_block: BlockId(bi as u32),
                    step_inst_idx: ii,
                    step_val: step_v,
                });
            }
        }
    }
    None
}

fn resolve_vec_access_origin(
    orig: VecPtrOrigin,
    inst_off: i64,
    stride: u64,
    cap: u64,
) -> Option<(VecElemAccessKind, u32)> {
    match orig {
        VecPtrOrigin::Base => {
            if inst_off < 0 || (inst_off as u64) >= stride {
                return None;
            }
            Some((VecElemAccessKind::BaseElem0, inst_off as u32))
        }
        VecPtrOrigin::ConstElemOff { elem_idx, field_off } => {
            let total = field_off.checked_add(inst_off)?;
            if total < 0 {
                return None;
            }
            let tu = total as u64;
            let final_elem = elem_idx.checked_add(tu / stride)?;
            if final_elem >= cap {
                return None;
            }
            let foff = (tu % stride) as u32;
            if final_elem == 0 {
                Some((VecElemAccessKind::BaseElem0, foff))
            } else {
                Some((VecElemAccessKind::ConstElem { elem_idx: final_elem }, foff))
            }
        }
        VecPtrOrigin::ElemAddr { idx, field_off } => {
            let total = field_off.checked_add(inst_off)?;
            if total < 0 || (total as u64) >= stride {
                return None;
            }
            Some((VecElemAccessKind::Indexed { idx }, total as u32))
        }
        VecPtrOrigin::PtrIv { iv_phi, field_off } => {
            let total = field_off.checked_add(inst_off)?;
            if total < 0 || (total as u64) >= stride {
                return None;
            }
            Some((VecElemAccessKind::PtrIv { iv_phi }, total as u32))
        }
        _ => None,
    }
}

fn is_sound_vec_ptr_cmp(
    op: ICmpOp,
    lhs: Val,
    rhs: Val,
    origins: &[Option<VecPtrOrigin>],
    consts: &[Option<u64>],
    is_end: impl Fn(Val) -> bool,
) -> bool {
    if matches!(op, ICmpOp::Eq | ICmpOp::Ne) {
        let l_base = matches!(
            origins[lhs.index()],
            Some(VecPtrOrigin::Base | VecPtrOrigin::IntCastOfBase)
        );
        let r_base = matches!(
            origins[rhs.index()],
            Some(VecPtrOrigin::Base | VecPtrOrigin::IntCastOfBase)
        );
        if (l_base && consts[rhs.index()] == Some(0)) || (r_base && consts[lhs.index()] == Some(0)) {
            return true;
        }
    }
    if matches!(
        op,
        ICmpOp::ULt | ICmpOp::ULe | ICmpOp::UGt | ICmpOp::UGe | ICmpOp::Eq | ICmpOp::Ne
    ) {
        let l_iv = matches!(
            origins[lhs.index()],
            Some(
                VecPtrOrigin::PtrIv { field_off: 0, .. }
                    | VecPtrOrigin::PtrIvStep { .. }
                    | VecPtrOrigin::IntCastOfPtrIv { .. }
            )
        );
        let r_iv = matches!(
            origins[rhs.index()],
            Some(
                VecPtrOrigin::PtrIv { field_off: 0, .. }
                    | VecPtrOrigin::PtrIvStep { .. }
                    | VecPtrOrigin::IntCastOfPtrIv { .. }
            )
        );
        if (l_iv && is_end(rhs)) || (r_iv && is_end(lhs)) {
            return true;
        }
    }
    false
}

/// Builds a verified, single-allocation `[hot_array | cold_array]` [`VecSplitPlan`] directly from
/// observed element byte accesses across `owner_fn` and all its closed-world callees.
fn build_auto_vec_split_plan(
    stride: u32,
    cap: u64,
    alloc_bytes: u64,
    accesses: &[VecAccessRecord],
    ivs: &[VecPtrIvInfo],
) -> Option<VecSplitPlan> {
    if accesses.is_empty() || stride < MIN_SPLIT_STRIDE {
        return None;
    }

    // 1. Collect atomic MemCpy blobs first (must be mutually non-overlapping).
    // Whole-element init `MemCpy(dst=elem+0, src=tmp, len=stride)` (e.g. `Vec::push(BigStruct)`)
    // is splittable across hot/cold planes in `rewrite_vec_fn`, so do NOT treat it as an atomic blob!
    let mut blobs: Vec<(u32, u32)> = Vec::new();
    for acc in accesses {
        if let VecAccessOp::MemCpyDst { off, len } = acc.op {
            if len == 0 || off + len > stride {
                return None;
            }
            if acc.is_init_store && off == 0 && len == stride {
                continue;
            }
            if !blobs.contains(&(off, off + len)) {
                blobs.push((off, off + len));
            }
        }
    }
    blobs.sort_unstable();
    for w in blobs.windows(2) {
        if w[0].1 > w[1].0 {
            return None;
        }
    }

    // 2. Collect scalar intervals outside blobs, rejecting any straddling or overlapping access!
    let mut regions: Vec<ByteRegion> = Vec::new();
    for &(lo, hi) in &blobs {
        let sz = hi - lo;
        let align = if lo % 8 == 0 && sz >= 8 { 8 } else if lo % 4 == 0 && sz >= 4 { 4 } else { 1 };
        regions.push(ByteRegion {
            orig_off: lo,
            size: sz,
            align,
            is_memcpy_blob: true,
            hot_weight: 0,
        });
    }

    let mut scalar_ranges: Vec<(u32, u32)> = Vec::new();
    for acc in accesses {
        if acc.is_memcpy() {
            continue;
        }
        let (lo, hi) = acc.byte_range();
        if hi > stride {
            return None;
        }
        // Check against MemCpy blobs: must be either strictly inside one blob or completely disjoint!
        let mut inside_blob = false;
        for &(blo, bhi) in &blobs {
            if lo >= blo && hi <= bhi {
                inside_blob = true;
                break;
            }
            if lo < bhi && hi > blo {
                // Straddles a MemCpy boundary -> reject!
                return None;
            }
        }
        if !inside_blob && !scalar_ranges.contains(&(lo, hi)) {
            scalar_ranges.push((lo, hi));
        }
    }
    scalar_ranges.sort_unstable();
    for w in scalar_ranges.windows(2) {
        if w[0].1 > w[1].0 {
            // Overlapping scalar loads/stores (e.g. type-punning / raw byte slice hash) -> reject!
            return None;
        }
    }
    for (lo, hi) in scalar_ranges {
        let sz = hi - lo;
        let align = sz.min(8).next_power_of_two();
        regions.push(ByteRegion {
            orig_off: lo,
            size: sz,
            align,
            is_memcpy_blob: false,
            hot_weight: 0,
        });
    }

    // Fill any unaccessed byte gaps as cold opaque padding regions so total layout covers [0..stride).
    regions.sort_by_key(|r| r.orig_off);
    let mut full_regions: Vec<ByteRegion> = Vec::new();
    let mut cur = 0u32;
    for r in regions {
        if r.orig_off > cur {
            let gap = r.orig_off - cur;
            full_regions.push(ByteRegion {
                orig_off: cur,
                size: gap,
                align: 1,
                is_memcpy_blob: false,
                hot_weight: 0,
            });
        }
        cur = r.orig_off + r.size;
        full_regions.push(r);
    }
    if cur < stride {
        full_regions.push(ByteRegion {
            orig_off: cur,
            size: stride - cur,
            align: 1,
            is_memcpy_blob: false,
            hot_weight: 0,
        });
    }

    // 3. Accumulate non-init read/post-write weights per region.
    for acc in accesses {
        if acc.is_init_store {
            continue;
        }
        let (lo, hi) = acc.byte_range();
        let ri = full_regions
            .iter()
            .position(|r| lo >= r.orig_off && hi <= r.orig_off + r.size)?;
        full_regions[ri].hot_weight = full_regions[ri].hot_weight.saturating_add(acc.weight);
    }

    let max_hot = full_regions.iter().map(|r| r.hot_weight).max().unwrap_or(0);
    if max_hot == 0 {
        return None;
    }

    let mut hot_idx = Vec::new();
    let mut cold_idx = Vec::new();
    let mut max_cold = 0u64;
    for (ri, r) in full_regions.iter().enumerate() {
        if r.hot_weight > 0 && !r.is_memcpy_blob && r.hot_weight.saturating_mul(MIN_HOT_COLD_SKEW) >= max_hot {
            hot_idx.push(ri);
        } else {
            cold_idx.push(ri);
            max_cold = max_cold.max(r.hot_weight);
        }
    }
    if hot_idx.is_empty() || cold_idx.is_empty() {
        return None;
    }
    if max_cold > 0 && max_hot < max_cold.saturating_mul(MIN_HOT_COLD_SKEW) {
        return None;
    }

    // Pack hot regions into Plane 0, cold regions into Plane 1.
    let (hot_stride, _hot_align, hot_offs) = pack_byte_regions(&full_regions, &hot_idx);
    let (cold_stride, cold_align, cold_offs) = pack_byte_regions(&full_regions, &cold_idx);

    // Require at least 2x hot-stride compression AND exact fit within existing `alloc_bytes`!
    if hot_stride > stride / 2 {
        return None;
    }
    let cold_base_off = align_up_u64(cap.checked_mul(hot_stride as u64)?, cold_align as u64);
    let total_bytes = cold_base_off.checked_add(cap.checked_mul(cold_stride as u64)?)?;
    if total_bytes > alloc_bytes {
        return None;
    }

    let mut region_map = vec![(false, 0u32); full_regions.len()];
    for (&ri, &off) in hot_idx.iter().zip(hot_offs.iter()) {
        region_map[ri] = (true, off);
    }
    for (&ri, &off) in cold_idx.iter().zip(cold_offs.iter()) {
        region_map[ri] = (false, off);
    }

    let plan = VecSplitPlan {
        hot_stride,
        cold_stride,
        cold_base_off,
        regions: full_regions,
        region_map,
    };

    // Verify every pointer-IV touches exclusively ONE plane (hot or cold), and if any function
    // has multiple IVs alongside an `EndPtr`, verify they all share one plane.
    let mut fn_iv_plane: BTreeMap<usize, bool> = BTreeMap::new();
    for iv in ivs {
        let mut iv_is_hot: Option<bool> = None;
        for acc in accesses {
            if acc.fn_idx == iv.fn_idx
                && matches!(acc.kind, VecElemAccessKind::PtrIv { iv_phi } if iv_phi == iv.phi_val)
            {
                let (lo, hi) = acc.byte_range();
                let (is_hot, _) = plan.map_access(lo, hi - lo)?;
                if let Some(prev) = iv_is_hot {
                    if prev != is_hot {
                        return None;
                    }
                } else {
                    iv_is_hot = Some(is_hot);
                }
            }
        }
        if let Some(is_hot) = iv_is_hot {
            if let Some(&prev_fn_plane) = fn_iv_plane.get(&iv.fn_idx) {
                if prev_fn_plane != is_hot {
                    return None;
                }
            } else {
                fn_iv_plane.insert(iv.fn_idx, is_hot);
            }
        }
    }

    Some(plan)
}

fn pack_byte_regions(regions: &[ByteRegion], subset: &[usize]) -> (u32, u32, Vec<u32>) {
    let mut order: Vec<(usize, usize)> = subset.iter().copied().enumerate().collect();
    order.sort_by(|&(_, a), &(_, b)| {
        regions[b]
            .align
            .cmp(&regions[a].align)
            .then_with(|| regions[b].size.cmp(&regions[a].size))
            .then_with(|| a.cmp(&b))
    });
    let mut cur = 0u32;
    let mut max_align = 1u32;
    let mut offs = vec![0u32; subset.len()];
    for (pos, ri) in order {
        let r = &regions[ri];
        max_align = max_align.max(r.align);
        cur = align_up_u32(cur, r.align);
        offs[pos] = cur;
        cur += r.size;
    }
    let stride = align_up_u32(cur, max_align).max(1);
    (stride, max_align, offs)
}

/// Resolves a candidate container root (`Vec<T>` 24B slot, `Box<[T]>` 16B slot, or direct-SSA
/// `alloc`/`alloc_zeroed` splat-array) and validates slot/dealloc exclusivity in `owner_fn`.
fn extract_owner_root(
    fns: &[Option<SsaFn>],
    owner_fid: usize,
    root: OwnerContainerRoot,
    dom: &DomTree,
    preds: &[Vec<BlockId>],
    consts: &[Option<u64>],
    alloc_syms: &AllocSyms,
    non_exclusive: &[bool],
) -> Option<OwnerRootInfo> {
    let f = fns[owner_fid].as_ref()?;
    let find_alloc_bytes = |mut ptr_v: Val| -> Option<(BlockId, u64)> {
        for _ in 0..5 {
            for (bi, b) in f.blocks.iter().enumerate() {
                for inst in &b.insts {
                    if let Inst::Call(ci) = inst
                        && alloc_syms.is_alloc(ci.target)
                        && ci.rets.iter().any(|&(_, _, rv)| rv == ptr_v)
                        && let Some(&(_, _, sz_v)) = ci.args.first()
                        && let Some(sz) = consts[sz_v.index()]
                    {
                        return Some((BlockId(bi as u32), sz));
                    }
                }
            }
            let mut stepped = None;
            for b in &f.blocks {
                for inst in &b.insts {
                    match *inst {
                        Inst::Copy { dst, src, .. } if dst == ptr_v => stepped = Some(src),
                        Inst::Bitcast { dst, dst_ty, src }
                            if dst == ptr_v
                                && matches!(dst_ty, Ty::Ptr | Ty::I64)
                                && matches!(f.val_ty[src.index()], Ty::Ptr | Ty::I64) =>
                        {
                            stepped = Some(src);
                        }
                        _ => {}
                    }
                }
            }
            ptr_v = stepped?;
        }
        None
    };

    match root {
        OwnerContainerRoot::VecSlot(slot) => {
            // Layout-order agnostic 24-byte `Vec<T>` slot discovery: supports any permutation of
            // `(ptr_off, cap_off, len_off)` in `{0, 8, 16}` (e.g. `(8, 0, 16)` or `(0, 8, 16)`).
            let mut stores_by_word: [Vec<(BlockId, Val)>; 3] = [Vec::new(), Vec::new(), Vec::new()];
            let mut loads_by_word: [Vec<(BlockId, Val)>; 3] = [Vec::new(), Vec::new(), Vec::new()];
            let mut stack_addrs: Vec<(BlockId, Val)> = Vec::new();

            for (bi, b) in f.blocks.iter().enumerate() {
                let bid = BlockId(bi as u32);
                for inst in &b.insts {
                    match *inst {
                        Inst::SlotStore { slot: s, off, val, .. } if s == slot => {
                            let wi = match off {
                                0 => 0,
                                8 => 1,
                                16 => 2,
                                _ => return None,
                            };
                            stores_by_word[wi].push((bid, val));
                        }
                        Inst::SlotLoad { dst, slot: s, off, .. } if s == slot => {
                            let wi = match off {
                                0 => 0,
                                8 => 1,
                                16 => 2,
                                _ => return None,
                            };
                            loads_by_word[wi].push((bid, dst));
                        }
                        Inst::SlotCopy { dst_slot, src_slot, .. }
                            if dst_slot == slot || src_slot == slot =>
                        {
                            return None;
                        }
                        Inst::StackAddr { dst, slot: s, off } if s == slot => {
                            if off != 0 {
                                return None;
                            }
                            stack_addrs.push((bid, dst));
                        }
                        _ => {}
                    }
                }
            }

            let mut ptr_word: Option<(usize, BlockId, Val, u64)> = None;
            for (wi, st) in stores_by_word.iter().enumerate() {
                if st.len() == 1
                    && let Some((_, alloc_bytes)) = find_alloc_bytes(st[0].1)
                {
                    if ptr_word.is_some() {
                        return None;
                    }
                    ptr_word = Some((wi, st[0].0, st[0].1, alloc_bytes));
                }
            }
            let (ptr_wi, init_block, ptr_init_val, alloc_bytes) = ptr_word?;
            let mut cap_word: Option<(usize, u64, u32)> = None;
            for (wi, st) in stores_by_word.iter().enumerate() {
                if wi == ptr_wi || st.len() != 1 || st[0].0 != init_block {
                    continue;
                }
                if let Some(c) = consts[st[0].1.index()]
                    && c >= MIN_VEC_SPLIT_CAP
                    && alloc_bytes > 0
                    && alloc_bytes % c == 0
                    && let Ok(st_u32) = u32::try_from(alloc_bytes / c)
                    && (MIN_SPLIT_STRIDE..=MAX_VEC_SPLIT_STRIDE).contains(&st_u32)
                {
                    if cap_word.is_some() {
                        return None;
                    }
                    cap_word = Some((wi, c, st_u32));
                }
            }
            let (cap_wi, cap, stride) = cap_word?;
            let len_wi = 3 - ptr_wi - cap_wi;
            let ptr_off = (ptr_wi as u32) * 8;
            let cap_off = (cap_wi as u32) * 8;
            let len_off = (len_wi as u32) * 8;
            let ptr_loads = std::mem::take(&mut loads_by_word[ptr_wi]);
            let mut len_loads: Vec<Val> = loads_by_word[len_wi].iter().map(|&(_, v)| v).collect();

            let (dead_grow_guards, promoted_lens) = verify_slot_addr_uses(
                fns,
                f,
                dom,
                preds,
                slot,
                Some((cap, cap_off, len_off, init_block)),
                &stack_addrs,
                consts,
                alloc_syms,
            )?;
            for lv in promoted_lens {
                if !len_loads.contains(&lv) {
                    len_loads.push(lv);
                }
            }

            Some(OwnerRootInfo {
                ptr_init_val,
                init_block,
                cap,
                alloc_bytes,
                stride,
                ptr_loads,
                len_loads,
                dead_grow_guards,
                vec_slot: Some((slot, ptr_off)),
                box_slot: None,
            })
        }
        OwnerContainerRoot::BoxSliceSlot(slot) => {
            let mut ptr_store: Option<(BlockId, Val)> = None;
            let mut len_store: Option<(BlockId, Val)> = None;
            let mut ptr_loads: Vec<(BlockId, Val)> = Vec::new();
            let mut len_loads: Vec<Val> = Vec::new();
            let mut stack_addrs: Vec<(BlockId, Val)> = Vec::new();

            for (bi, b) in f.blocks.iter().enumerate() {
                let bid = BlockId(bi as u32);
                for inst in &b.insts {
                    match *inst {
                        Inst::SlotStore { slot: s, off: 0, val, .. } if s == slot => {
                            if ptr_store.is_some() {
                                return None;
                            }
                            ptr_store = Some((bid, val));
                        }
                        Inst::SlotStore { slot: s, off: 8, val, .. } if s == slot => {
                            if len_store.is_some() {
                                return None;
                            }
                            len_store = Some((bid, val));
                        }
                        Inst::SlotStore { slot: s, .. } if s == slot => return None,
                        Inst::SlotLoad { dst, slot: s, off: 0, .. } if s == slot => {
                            ptr_loads.push((bid, dst));
                        }
                        Inst::SlotLoad { dst, slot: s, off: 8, .. } if s == slot => {
                            len_loads.push(dst);
                        }
                        Inst::SlotCopy { dst_slot, src_slot, .. }
                            if dst_slot == slot || src_slot == slot =>
                        {
                            return None;
                        }
                        Inst::StackAddr { dst, slot: s, off } if s == slot => {
                            if off != 0 {
                                return None;
                            }
                            stack_addrs.push((bid, dst));
                        }
                        _ => {}
                    }
                }
            }

            let ((init_block, ptr_init_val), (len_block, len_val)) = (ptr_store?, len_store?);
            if init_block != len_block {
                return None;
            }
            let cap = consts[len_val.index()]?;
            if cap < MIN_VEC_SPLIT_CAP {
                return None;
            }
            let (_, alloc_bytes) = find_alloc_bytes(ptr_init_val)?;
            if alloc_bytes == 0 || alloc_bytes % cap != 0 {
                return None;
            }
            let stride = u32::try_from(alloc_bytes / cap).ok()?;
            if !(MIN_SPLIT_STRIDE..=MAX_VEC_SPLIT_STRIDE).contains(&stride) {
                return None;
            }
            len_loads.push(len_val);
            for (vi, c) in consts.iter().enumerate() {
                if *c == Some(cap) {
                    len_loads.push(Val(vi as u32));
                }
            }

            let _ = verify_slot_addr_uses(
                fns,
                f,
                dom,
                preds,
                slot,
                None,
                &stack_addrs,
                consts,
                alloc_syms,
            )?;

            Some(OwnerRootInfo {
                ptr_init_val,
                init_block,
                cap,
                alloc_bytes,
                stride,
                ptr_loads,
                len_loads,
                dead_grow_guards: Vec::new(),
                vec_slot: None,
                box_slot: Some(slot),
            })
        }
        OwnerContainerRoot::DirectAlloc(ptr_init_val) => {
            let (init_block, alloc_bytes) = find_alloc_bytes(ptr_init_val)?;
            if alloc_bytes < MIN_VEC_SPLIT_CAP.saturating_mul(MIN_SPLIT_STRIDE as u64) {
                return None;
            }
            let stride = infer_direct_alloc_stride(
                f,
                ptr_init_val,
                alloc_bytes,
                consts,
                non_exclusive,
                fns.len(),
            )?;
            let cap = alloc_bytes / stride as u64;
            if cap < MIN_VEC_SPLIT_CAP {
                return None;
            }
            let mut len_loads = Vec::new();
            for (vi, c) in consts.iter().enumerate() {
                if *c == Some(cap) {
                    len_loads.push(Val(vi as u32));
                }
            }
            Some(OwnerRootInfo {
                ptr_init_val,
                init_block,
                cap,
                alloc_bytes,
                stride,
                ptr_loads: Vec::new(),
                len_loads,
                dead_grow_guards: Vec::new(),
                vec_slot: None,
                box_slot: None,
            })
        }
    }
}

/// Verifies every `StackAddr(slot, 0)` use is either a provably dead `grow_one` (for `Vec`)
/// or a verified trivial dealloc-only `drop_glue` callee.
fn verify_slot_addr_uses(
    fns: &[Option<SsaFn>],
    f: &SsaFn,
    dom: &DomTree,
    preds: &[Vec<BlockId>],
    slot: SlotId,
    vec_grow_ctx: Option<(u64, u32, u32, BlockId)>,
    stack_addrs: &[(BlockId, Val)],
    consts: &[Option<u64>],
    alloc_syms: &AllocSyms,
) -> Option<(Vec<(BlockId, BlockId)>, Vec<Val>)> {
    let mut slot_addr_vals: Vec<Val> = stack_addrs.iter().map(|&(_, v)| v).collect();
    for _ in 0..4 {
        let mut added = false;
        for b in &f.blocks {
            for inst in &b.insts {
                if let Inst::Copy { dst, src, .. } | Inst::Bitcast { dst, src, .. } = *inst
                    && slot_addr_vals.contains(&src)
                    && !slot_addr_vals.contains(&dst)
                {
                    slot_addr_vals.push(dst);
                    added = true;
                }
            }
        }
        if !added {
            break;
        }
    }

    let mut dead_grow_guards: Vec<(BlockId, BlockId)> = Vec::new();
    let mut promoted_lens: Vec<Val> = Vec::new();
    for (bi, b) in f.blocks.iter().enumerate() {
        let bid = BlockId(bi as u32);
        for phi in &b.phis {
            if phi.args.iter().any(|&(_, v)| slot_addr_vals.contains(&v)) {
                return None;
            }
        }
        for inst in &b.insts {
            match inst {
                Inst::Copy { dst, src, .. } | Inst::Bitcast { dst, src, .. }
                    if slot_addr_vals.contains(src) && slot_addr_vals.contains(dst) => {}
                Inst::Call(ci) if ci.args.iter().any(|&(_, _, v)| slot_addr_vals.contains(&v)) => {
                    if let Some((cap, cap_off, len_off, init_block)) = vec_grow_ctx
                        && let Some((guard_bb, len_next_opt)) = is_provably_dead_grow_block(
                            f, dom, preds, slot, cap, cap_off, len_off, init_block, bid, consts,
                        )
                    {
                        if !dead_grow_guards.contains(&(guard_bb, bid)) {
                            dead_grow_guards.push((guard_bb, bid));
                        }
                        if let Some(ln) = len_next_opt
                            && !promoted_lens.contains(&ln)
                        {
                            promoted_lens.push(ln);
                        }
                        continue;
                    }
                    if let CallTarget::Direct(dfid) = ci.target
                        && ci.args.len() == 1
                        && ci.args[0].0 == AbiReg::Gpr(0)
                        && is_trivial_vec_dealloc_fn(fns, dfid as usize, alloc_syms, 0)
                    {
                        continue;
                    }
                    return None;
                }
                _ => {
                    let mut uses = false;
                    inst.for_each_use(|u| {
                        if slot_addr_vals.contains(&u) {
                            uses = true;
                        }
                    });
                    if uses {
                        return None;
                    }
                }
            }
        }
        let mut term_uses = false;
        b.term.for_each_use(|u| {
            if slot_addr_vals.contains(&u) {
                term_uses = true;
            }
        });
        if term_uses {
            return None;
        }
    }
    Some((dead_grow_guards, promoted_lens))
}

/// Infers a unique element stride (`32..=4096 B`) dividing `alloc_bytes` (with `cap >= 64`)
/// for a pure-SSA `ptr_init_val = alloc/alloc_zeroed(alloc_bytes, align)` splat-array / `Box<[T]>`.
fn infer_direct_alloc_stride(
    f: &SsaFn,
    ptr_init_val: Val,
    alloc_bytes: u64,
    consts: &[Option<u64>],
    non_exclusive: &[bool],
    n_fns: usize,
) -> Option<u32> {
    let mut base_vals: Vec<Val> = vec![ptr_init_val];
    for _ in 0..4 {
        let mut added = false;
        for b in &f.blocks {
            for inst in &b.insts {
                if let Inst::Copy { dst, src, .. } | Inst::Bitcast { dst, src, .. } = *inst
                    && base_vals.contains(&src)
                    && !base_vals.contains(&dst)
                {
                    base_vals.push(dst);
                    added = true;
                }
            }
        }
        if !added {
            break;
        }
    }

    let valid_stride = |s: u64| -> Option<u32> {
        let su = u32::try_from(s).ok()?;
        if (MIN_SPLIT_STRIDE..=MAX_VEC_SPLIT_STRIDE).contains(&su)
            && alloc_bytes % s == 0
            && alloc_bytes / s >= MIN_VEC_SPLIT_CAP
        {
            Some(su)
        } else {
            None
        }
    };

    let mut scale_of: Vec<Option<u64>> = vec![None; f.val_ty.len()];
    for b in &f.blocks {
        for inst in &b.insts {
            match *inst {
                Inst::IntBinImm { dst, op: IntBinOp::Shl, imm, .. } if imm < 32 => {
                    scale_of[dst.index()] = Some(1u64 << imm);
                }
                Inst::IntBinImm { dst, op: IntBinOp::Mul, imm, .. } => {
                    scale_of[dst.index()] = Some(imm);
                }
                Inst::IntBin { dst, op: IntBinOp::Mul, lhs, rhs, .. } => {
                    if let Some(c) = consts[rhs.index()].or(consts[lhs.index()]) {
                        scale_of[dst.index()] = Some(c);
                    }
                }
                _ => {}
            }
        }
    }

    let mut iv_phis: Vec<Val> = Vec::new();
    for b in &f.blocks {
        for phi in &b.phis {
            if phi.ty == Ty::Ptr && phi.args.iter().any(|&(_, v)| base_vals.contains(&v)) {
                iv_phis.push(phi.dst);
            }
        }
    }

    let mut found: Option<u32> = None;
    let mut record = |cand: u32| -> bool {
        if let Some(prev) = found {
            prev == cand
        } else {
            found = Some(cand);
            true
        }
    };

    for b in &f.blocks {
        for inst in &b.insts {
            match *inst {
                Inst::IntBinImm { ty: Ty::Ptr, op: IntBinOp::Add, lhs, imm, .. }
                    if iv_phis.contains(&lhs) =>
                {
                    if let Some(s) = valid_stride(imm)
                        && !record(s)
                    {
                        return None;
                    }
                }
                Inst::IntBin { ty: Ty::Ptr, op: IntBinOp::Add, lhs, rhs, .. } => {
                    let off_v = if base_vals.contains(&lhs) {
                        Some(rhs)
                    } else if base_vals.contains(&rhs) {
                        Some(lhs)
                    } else {
                        None
                    };
                    if let Some(ov) = off_v
                        && let Some(sc) = scale_of[ov.index()]
                        && let Some(s) = valid_stride(sc)
                        && !record(s)
                    {
                        return None;
                    }
                }
                Inst::PtrIdx { base, idx, scale, .. } if base_vals.contains(&base) => {
                    let cand = if scale == 0 {
                        scale_of[idx.index()]
                    } else if scale < 32 {
                        Some(1u64 << scale)
                    } else {
                        None
                    };
                    if let Some(sc) = cand
                        && let Some(s) = valid_stride(sc)
                        && !record(s)
                    {
                        return None;
                    }
                }
                Inst::LoadIdx { base, idx, scale, .. } | Inst::StoreIdx { base, idx, scale, .. }
                    if base_vals.contains(&base) && scale == 0 =>
                {
                    if let Some(sc) = scale_of[idx.index()]
                        && let Some(s) = valid_stride(sc)
                        && !record(s)
                    {
                        return None;
                    }
                }
                Inst::Call(ref ci) => {
                    if let CallTarget::Direct(cfid) = ci.target
                        && (cfid as usize) < n_fns
                        && !non_exclusive[cfid as usize]
                        && ci.args.iter().any(|&(r, _, v)| r == AbiReg::Gpr(0) && base_vals.contains(&v))
                        && let Some(&(_, _, lv)) = ci.args.iter().find(|&&(r, _, _)| r == AbiReg::Gpr(1))
                        && let Some(cap) = consts[lv.index()]
                        && cap >= MIN_VEC_SPLIT_CAP
                        && alloc_bytes % cap == 0
                        && let Some(s) = valid_stride(alloc_bytes / cap)
                        && !record(s)
                    {
                        return None;
                    }
                }
                _ => {}
            }
        }
    }

    found
}

/// Discovers, formally verifies, and transforms a single closed-world heap container (`Vec<T>`,
/// `Box<[T]>`, or direct-SSA splat-array) in `owner_fid` along with all its exclusive callees.
fn try_transmute_closed_world_container(
    fns: &mut [Option<SsaFn>],
    owner_fid: usize,
    root: OwnerContainerRoot,
    alloc_syms: &AllocSyms,
    non_exclusive: &[bool],
    direct_calls: &[u32],
) -> Option<(usize, Val)> {
    let f = fns[owner_fid].as_ref()?;
    let (dom, block_weights) = compute_block_weights(f);
    let mut preds: Vec<Vec<BlockId>> = vec![Vec::new(); f.blocks.len()];
    for (bi, b) in f.blocks.iter().enumerate() {
        let src = BlockId(bi as u32);
        b.for_each_succ(|dst| preds[dst.index()].push(src));
    }

    // Collect constants across `owner_fn`.
    let n_vals = f.val_ty.len();
    let mut consts: Vec<Option<u64>> = vec![None; n_vals];
    for &bid in &dom.rpo {
        for inst in &f.blocks[bid.index()].insts {
            match *inst {
                Inst::Const { dst, val, .. } => consts[dst.index()] = Some(val),
                Inst::Copy { dst, src, .. } => consts[dst.index()] = consts[src.index()],
                _ => {}
            }
        }
    }

    let info = extract_owner_root(
        fns,
        owner_fid,
        root,
        &dom,
        &preds,
        &consts,
        alloc_syms,
        non_exclusive,
    )?;
    let ptr_init_val = info.ptr_init_val;
    let _init_block = info.init_block;
    let cap = info.cap;
    let alloc_bytes = info.alloc_bytes;
    let stride = info.stride;
    let stride_u64 = stride as u64;
    let stride_i64 = stride as i64;

    // 3. Propagate pointer provenance from `ptr_init_val` + slot pointer loads + local
    //    `black_box` pass-throughs + in-owner pointer IVs across `owner_fn`.
    let (_, scaled) = collect_constants_and_scaled_indices(f, &dom, stride_u64);
    let bb_pass = collect_local_black_box_passthroughs(f);

    let mut origins: Vec<Option<VecPtrOrigin>> = vec![None; n_vals];
    origins[ptr_init_val.index()] = Some(VecPtrOrigin::Base);
    for &(_, pl) in &info.ptr_loads {
        origins[pl.index()] = Some(VecPtrOrigin::Base);
    }

    let mut is_len_val = vec![false; n_vals];
    for &lv in &info.len_loads {
        is_len_val[lv.index()] = true;
    }
    for (&dst, &src) in &bb_pass {
        if is_len_val[src.index()] {
            is_len_val[dst.index()] = true;
        }
    }

    let mut ivs: Vec<VecPtrIvInfo> = Vec::new();
    let mut ends: Vec<VecEndPtrInfo> = Vec::new();

    for _iter in 0..8 {
        let mut changed = false;
        for (&dst, &src) in &bb_pass {
            if origins[dst.index()].is_none() && origins[src.index()] == Some(VecPtrOrigin::Base) {
                origins[dst.index()] = Some(if f.val_ty[dst.index()] == Ty::Ptr {
                    VecPtrOrigin::Base
                } else {
                    VecPtrOrigin::IntCastOfBase
                });
                changed = true;
            }
        }
        for &bid in &dom.rpo {
            let b = &f.blocks[bid.index()];
            for phi in &b.phis {
                let any_derived = phi.args.iter().any(|&(_, v)| origins[v.index()].is_some());
                if !any_derived || origins[phi.dst.index()].is_some() {
                    continue;
                }
                if let Some(iv) =
                    match_vec_ptr_iv_phi(f, owner_fid, bid, phi, &origins, &consts, stride_i64)
                {
                    origins[phi.dst.index()] =
                        Some(VecPtrOrigin::PtrIv { iv_phi: phi.dst, field_off: 0 });
                    origins[iv.step_val.index()] =
                        Some(VecPtrOrigin::PtrIvStep { iv_phi: phi.dst });
                    ivs.push(iv);
                    changed = true;
                } else {
                    return None;
                }
            }
            for inst in &b.insts {
                let Some(dst) = inst.dst() else { continue };
                if origins[dst.index()].is_some() {
                    continue;
                }
                let new_o = match *inst {
                    Inst::Copy { src, .. } => origins[src.index()],
                    Inst::Bitcast { dst_ty, src, .. } if origins[src.index()].is_some() => {
                        match (origins[src.index()].unwrap(), dst_ty) {
                            (VecPtrOrigin::Base, Ty::I64) => Some(VecPtrOrigin::IntCastOfBase),
                            (VecPtrOrigin::IntCastOfBase, Ty::Ptr) => Some(VecPtrOrigin::Base),
                            (VecPtrOrigin::Base, Ty::Ptr) => Some(VecPtrOrigin::Base),
                            (VecPtrOrigin::PtrIv { iv_phi, field_off: 0 }, Ty::I64) => {
                                Some(VecPtrOrigin::IntCastOfPtrIv { iv_phi })
                            }
                            (VecPtrOrigin::ElemAddr { idx, field_off: 0 }, Ty::I64)
                                if is_len_val[idx.index()] =>
                            {
                                Some(VecPtrOrigin::IntCastOfEndPtr)
                            }
                            (VecPtrOrigin::ConstElemOff { elem_idx, field_off: 0 }, Ty::I64)
                                if elem_idx == cap =>
                            {
                                Some(VecPtrOrigin::IntCastOfEndPtr)
                            }
                            _ => return None,
                        }
                    }
                    Inst::IntBinImm { ty: Ty::Ptr, op: IntBinOp::Add, lhs, imm, .. }
                        if origins[lhs.index()].is_some() =>
                    {
                        let o = origins[lhs.index()].unwrap();
                        if o == VecPtrOrigin::Base && imm == alloc_bytes {
                            ends.push(VecEndPtrInfo {
                                fn_idx: owner_fid,
                                block: bid,
                                val: dst,
                                base_ptr: lhs,
                                len_val: None,
                                const_elems: cap,
                            });
                            Some(VecPtrOrigin::ConstElemOff { elem_idx: cap, field_off: 0 })
                        } else {
                            Some(o.add_const_off(imm as i64, stride_u64)?)
                        }
                    }
                    Inst::IntBin { ty: Ty::Ptr, op: IntBinOp::Add, lhs, rhs, .. } => {
                        let (ptr_v, off_v) = if origins[lhs.index()].is_some() {
                            (lhs, rhs)
                        } else if origins[rhs.index()].is_some() {
                            (rhs, lhs)
                        } else {
                            continue;
                        };
                        if origins[off_v.index()].is_some() {
                            return None;
                        }
                        let o = origins[ptr_v.index()].unwrap();
                        if let Some(c) = consts[off_v.index()] {
                            if o == VecPtrOrigin::Base && c == alloc_bytes {
                                ends.push(VecEndPtrInfo {
                                    fn_idx: owner_fid,
                                    block: bid,
                                    val: dst,
                                    base_ptr: ptr_v,
                                    len_val: None,
                                    const_elems: cap,
                                });
                                Some(VecPtrOrigin::ConstElemOff { elem_idx: cap, field_off: 0 })
                            } else {
                                Some(o.add_const_off(c as i64, stride_u64)?)
                            }
                        } else if let Some(sc) = scaled[off_v.index()]
                            && sc.scale == stride_u64
                            && o == VecPtrOrigin::Base
                        {
                            if is_len_val[sc.idx.index()] {
                                ends.push(VecEndPtrInfo {
                                    fn_idx: owner_fid,
                                    block: bid,
                                    val: dst,
                                    base_ptr: ptr_v,
                                    len_val: Some(sc.idx),
                                    const_elems: 0,
                                });
                            }
                            Some(VecPtrOrigin::ElemAddr { idx: sc.idx, field_off: 0 })
                        } else {
                            return None;
                        }
                    }
                    Inst::PtrIdx { base, idx, scale, .. } if origins[base.index()].is_some() => {
                        if origins[idx.index()].is_some() {
                            return None;
                        }
                        let o = origins[base.index()].unwrap();
                        if let Some(c) = consts[idx.index()]
                            && scale < 64
                        {
                            let delta = c.wrapping_shl(scale as u32);
                            if o == VecPtrOrigin::Base && delta == alloc_bytes {
                                ends.push(VecEndPtrInfo {
                                    fn_idx: owner_fid,
                                    block: bid,
                                    val: dst,
                                    base_ptr: base,
                                    len_val: None,
                                    const_elems: cap,
                                });
                                Some(VecPtrOrigin::ConstElemOff { elem_idx: cap, field_off: 0 })
                            } else {
                                Some(o.add_const_off(delta as i64, stride_u64)?)
                            }
                        } else if o == VecPtrOrigin::Base
                            && scale == 0
                            && let Some(sc) = scaled[idx.index()]
                            && sc.scale == stride_u64
                        {
                            if is_len_val[sc.idx.index()] {
                                ends.push(VecEndPtrInfo {
                                    fn_idx: owner_fid,
                                    block: bid,
                                    val: dst,
                                    base_ptr: base,
                                    len_val: Some(sc.idx),
                                    const_elems: 0,
                                });
                            }
                            Some(VecPtrOrigin::ElemAddr { idx: sc.idx, field_off: 0 })
                        } else if o == VecPtrOrigin::Base
                            && scale < 64
                            && (1u64 << scale) == stride_u64
                        {
                            if is_len_val[idx.index()] {
                                ends.push(VecEndPtrInfo {
                                    fn_idx: owner_fid,
                                    block: bid,
                                    val: dst,
                                    base_ptr: base,
                                    len_val: Some(idx),
                                    const_elems: 0,
                                });
                            }
                            Some(VecPtrOrigin::ElemAddr { idx, field_off: 0 })
                        } else {
                            return None;
                        }
                    }
                    _ => None,
                };
                if let Some(o) = new_o {
                    origins[dst.index()] = Some(o);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    let is_derived = |v: Val| origins.get(v.index()).copied().flatten().is_some();
    let is_end = |v: Val| {
        ends.iter().any(|e| e.val == v)
            || matches!(origins[v.index()], Some(VecPtrOrigin::IntCastOfEndPtr))
    };

    // Distinguish write-only initialization blocks (0 container loads -> `is_init_store = true`)
    // from read-modify-write loops (container load + store -> hot weight!).
    let mut block_has_load = vec![false; f.blocks.len()];
    for &bid in &dom.rpo {
        if f.blocks[bid.index()].insts.iter().any(|i| {
            matches!(*i, Inst::Load { ptr, .. } if is_derived(ptr))
                || matches!(*i, Inst::LoadIdx { base, .. } if is_derived(base))
        }) {
            block_has_load[bid.index()] = true;
        }
    }

    let mut accesses: Vec<VecAccessRecord> = Vec::new();
    let mut callee_call_counts: BTreeMap<usize, (u32, u64)> = BTreeMap::new();
    let mut owner_ptr_bases: BTreeMap<BlockId, Vec<(usize, Val)>> = BTreeMap::new();
    let bb_src_vals: Vec<Val> = bb_pass.values().copied().collect();

    for &bid in &dom.rpo {
        let b = &f.blocks[bid.index()];
        let w = block_weights[bid.index()];
        for (ii, inst) in b.insts.iter().enumerate() {
            match *inst {
                Inst::SlotStore { slot: s, off, val, .. }
                    if info.vec_slot == Some((s, off)) && val == ptr_init_val => {}
                Inst::SlotStore { slot: s, off: 0, val, .. }
                    if info.box_slot == Some(s) && val == ptr_init_val => {}
                Inst::SlotStore { val, .. }
                    if is_derived(val)
                        && origins[val.index()] == Some(VecPtrOrigin::Base)
                        && bb_src_vals.contains(&val) => {}
                Inst::Load { ty, ptr, off, .. } if is_derived(ptr) => {
                    let (kind, foff) = resolve_vec_access_origin(
                        origins[ptr.index()].unwrap(),
                        off as i64,
                        stride_u64,
                        cap,
                    )?;
                    if foff + ty.bytes() > stride {
                        return None;
                    }
                    accesses.push(VecAccessRecord {
                        fn_idx: owner_fid,
                        block: bid,
                        inst_idx: ii,
                        kind,
                        op: VecAccessOp::Load { off: foff, size: ty.bytes() },
                        is_init_store: false,
                        weight: w,
                    });
                    if !matches!(kind, VecElemAccessKind::PtrIv { .. }) {
                        if let Some(base_v) = find_base_ptr_for_access(f, bid, ii, ptr, &origins) {
                            owner_ptr_bases.entry(bid).or_default().push((ii, base_v));
                        }
                    }
                }
                Inst::Store { ty, ptr, off, val } => {
                    if is_derived(val) {
                        return None;
                    }
                    if is_derived(ptr) {
                        let (kind, foff) = resolve_vec_access_origin(
                            origins[ptr.index()].unwrap(),
                            off as i64,
                            stride_u64,
                            cap,
                        )?;
                        if foff + ty.bytes() > stride {
                            return None;
                        }
                        accesses.push(VecAccessRecord {
                            fn_idx: owner_fid,
                            block: bid,
                            inst_idx: ii,
                            kind,
                            op: VecAccessOp::Store { off: foff, size: ty.bytes() },
                            is_init_store: !block_has_load[bid.index()],
                            weight: w,
                        });
                        if !matches!(kind, VecElemAccessKind::PtrIv { .. }) {
                            if let Some(base_v) = find_base_ptr_for_access(f, bid, ii, ptr, &origins) {
                                owner_ptr_bases.entry(bid).or_default().push((ii, base_v));
                            }
                        }
                    }
                }
                Inst::MemCpy { dst, src, len } if is_derived(dst) || is_derived(src) => {
                    if is_derived(src) {
                        return None;
                    }
                    let (kind, foff) = resolve_vec_access_origin(
                        origins[dst.index()].unwrap(),
                        0,
                        stride_u64,
                        cap,
                    )?;
                    if len == 0 || foff + len > stride {
                        return None;
                    }
                    accesses.push(VecAccessRecord {
                        fn_idx: owner_fid,
                        block: bid,
                        inst_idx: ii,
                        kind,
                        op: VecAccessOp::MemCpyDst { off: foff, len },
                        is_init_store: true,
                        weight: w,
                    });
                    if !matches!(kind, VecElemAccessKind::PtrIv { .. }) {
                        if let Some(base_v) = find_base_ptr_for_access(f, bid, ii, dst, &origins) {
                            owner_ptr_bases.entry(bid).or_default().push((ii, base_v));
                        }
                    }
                }
                Inst::ICmp { op, lhs, rhs, .. } if is_derived(lhs) || is_derived(rhs) => {
                    if !is_sound_vec_ptr_cmp(op, lhs, rhs, &origins, &consts, is_end) {
                        return None;
                    }
                }
                Inst::ICmpImm { op, lhs, imm, .. } if is_derived(lhs) => {
                    if !(matches!(op, ICmpOp::Eq | ICmpOp::Ne)
                        && imm == 0
                        && matches!(
                            origins[lhs.index()],
                            Some(VecPtrOrigin::Base | VecPtrOrigin::IntCastOfBase)
                        ))
                    {
                        return None;
                    }
                }
                Inst::Call(ref ci) => {
                    let any_derived_arg = ci.args.iter().any(|&(_, _, v)| is_derived(v));
                    if !any_derived_arg {
                        if let CallTarget::Indirect(cv) = ci.target
                            && is_derived(cv)
                        {
                            return None;
                        }
                        continue;
                    }
                    if alloc_syms.is_dealloc(ci.target)
                        && ci.args.first().is_some_and(|&(_, _, v)| {
                            matches!(
                                origins[v.index()],
                                Some(VecPtrOrigin::Base | VecPtrOrigin::IntCastOfBase)
                            )
                        })
                        && ci.args.iter().skip(1).all(|&(_, _, v)| !is_derived(v))
                    {
                        continue;
                    }
                    let CallTarget::Direct(cfid) = ci.target else {
                        return None;
                    };
                    let cfid = cfid as usize;
                    if cfid == owner_fid || cfid >= fns.len() || non_exclusive[cfid] {
                        return None;
                    }
                    let ok_arg0 = ci.args.iter().any(|&(r, _, v)| {
                        r == AbiReg::Gpr(0)
                            && matches!(
                                origins[v.index()],
                                Some(VecPtrOrigin::Base | VecPtrOrigin::IntCastOfBase)
                            )
                    });
                    let ok_arg1 = ci
                        .args
                        .iter()
                        .any(|&(r, _, v)| r == AbiReg::Gpr(1) && is_len_val[v.index()]);
                    let extra_derived = ci
                        .args
                        .iter()
                        .any(|&(r, _, v)| r != AbiReg::Gpr(0) && is_derived(v));
                    if !ok_arg0 || !ok_arg1 || extra_derived {
                        return None;
                    }
                    let entry = callee_call_counts.entry(cfid).or_insert((0, 0));
                    entry.0 += 1;
                    entry.1 = entry.1.saturating_add(w);
                }
                Inst::LoadIdx { ty, base, idx, scale, .. } if is_derived(base) || is_derived(idx) => {
                    if is_derived(idx) || scale != 0 {
                        return None;
                    }
                    let sc = scaled[idx.index()]?;
                    if sc.scale != stride_u64 {
                        return None;
                    }
                    let foff = match origins[base.index()].unwrap() {
                        VecPtrOrigin::Base => 0u32,
                        VecPtrOrigin::ConstElemOff { elem_idx: 0, field_off } if field_off >= 0 => {
                            field_off as u32
                        }
                        _ => return None,
                    };
                    if foff + ty.bytes() > stride {
                        return None;
                    }
                    accesses.push(VecAccessRecord {
                        fn_idx: owner_fid,
                        block: bid,
                        inst_idx: ii,
                        kind: VecElemAccessKind::Indexed { idx: sc.idx },
                        op: VecAccessOp::Load { off: foff, size: ty.bytes() },
                        is_init_store: false,
                        weight: w,
                    });
                    if let Some(base_v) = find_base_ptr_for_access(f, bid, ii, base, &origins) {
                        owner_ptr_bases.entry(bid).or_default().push((ii, base_v));
                    }
                }
                Inst::StoreIdx { ty, base, idx, scale, val }
                    if is_derived(base) || is_derived(idx) || is_derived(val) =>
                {
                    if is_derived(idx) || is_derived(val) || scale != 0 {
                        return None;
                    }
                    let sc = scaled[idx.index()]?;
                    if sc.scale != stride_u64 {
                        return None;
                    }
                    let foff = match origins[base.index()].unwrap() {
                        VecPtrOrigin::Base => 0u32,
                        VecPtrOrigin::ConstElemOff { elem_idx: 0, field_off } if field_off >= 0 => {
                            field_off as u32
                        }
                        _ => return None,
                    };
                    if foff + ty.bytes() > stride {
                        return None;
                    }
                    accesses.push(VecAccessRecord {
                        fn_idx: owner_fid,
                        block: bid,
                        inst_idx: ii,
                        kind: VecElemAccessKind::Indexed { idx: sc.idx },
                        op: VecAccessOp::Store { off: foff, size: ty.bytes() },
                        is_init_store: !block_has_load[bid.index()],
                        weight: w,
                    });
                    if let Some(base_v) = find_base_ptr_for_access(f, bid, ii, base, &origins) {
                        owner_ptr_bases.entry(bid).or_default().push((ii, base_v));
                    }
                }
                Inst::Copy { .. }
                | Inst::Bitcast { .. }
                | Inst::IntBin { .. }
                | Inst::IntBinImm { .. }
                | Inst::PtrIdx { .. }
                | Inst::Prefetch { .. } => {
                    let mut uses = false;
                    inst.for_each_use(|u| {
                        if is_derived(u) {
                            uses = true;
                        }
                    });
                    if uses && !matches!(inst, Inst::Prefetch { .. }) && !inst.dst().is_some_and(is_derived)
                    {
                        return None;
                    }
                }
                _ => {
                    let mut uses = false;
                    inst.for_each_use(|u| {
                        if is_derived(u) {
                            uses = true;
                        }
                    });
                    if uses {
                        return None;
                    }
                }
            }
        }
        match &b.term {
            Terminator::BrICmp { op, lhs, rhs, .. } if is_derived(*lhs) || is_derived(*rhs) => {
                if !is_sound_vec_ptr_cmp(*op, *lhs, *rhs, &origins, &consts, is_end) {
                    return None;
                }
            }
            Terminator::BrICmpImm { op, lhs, imm: 0, .. }
                if matches!(op, ICmpOp::Eq | ICmpOp::Ne)
                    && matches!(
                        origins[lhs.index()],
                        Some(VecPtrOrigin::Base | VecPtrOrigin::IntCastOfBase)
                    ) => {}
            _ => {
                let mut leaks = false;
                b.term.for_each_use(|u| {
                    if is_derived(u) {
                        leaks = true;
                    }
                });
                if leaks {
                    return None;
                }
            }
        }
    }

    if callee_call_counts.is_empty() && accesses.is_empty() {
        return None;
    }

    // 4. Verify 100% module-wide caller exclusivity for every callee AND verify each callee's body!
    for (&cfid, &(our_calls, call_w)) in &callee_call_counts {
        if direct_calls[cfid] != our_calls {
            return None;
        }
        let cf = fns[cfid].as_ref()?;
        if !analyze_closed_world_vec_callee(
            cf,
            cfid,
            stride,
            cap,
            call_w,
            &mut accesses,
            &mut ivs,
            &mut ends,
        ) {
            return None;
        }
    }

    // 5. Build verified single-allocation Hot/Cold Split plan!
    let plan = build_auto_vec_split_plan(stride, cap, alloc_bytes, &accesses, &ivs)?;

    // 6. Atomically rewrite `owner_fn` + every exclusive closed-world callee with full rollback!
    let mut touched_fids: Vec<usize> = vec![owner_fid];
    touched_fids.extend(callee_call_counts.keys().copied());
    let backups: Vec<(usize, SsaFn)> = touched_fids
        .iter()
        .map(|&fid| (fid, fns[fid].as_ref().unwrap().clone()))
        .collect();

    let mut total_rewritten = 0usize;
    let mut ok = true;

    // 6a. Fold provably unreachable `grow_one` guards in `owner_fn` so `grow_one` can never run.
    if let Some(of) = fns[owner_fid].as_mut() {
        for &(guard_bb, grow_bb) in &info.dead_grow_guards {
            let new_term = match of.blocks[guard_bb.index()].term {
                Terminator::BrICmp { then_bb, else_bb, .. }
                | Terminator::BrICmpImm { then_bb, else_bb, .. }
                    if else_bb == grow_bb =>
                {
                    Some(Terminator::Jump(then_bb))
                }
                Terminator::BrICmp { then_bb, else_bb, .. }
                | Terminator::BrICmpImm { then_bb, else_bb, .. }
                    if then_bb == grow_bb =>
                {
                    Some(Terminator::Jump(else_bb))
                }
                _ => None,
            };
            if let Some(t) = new_term {
                of.blocks[guard_bb.index()].term = t;
            }
        }
    }

    // 6b. Rewrite every touched function (`owner_fn` + callees).
    for &fid in &touched_fids {
        let Some(f_mut) = fns[fid].as_mut() else {
            ok = false;
            break;
        };
        let fn_accesses: Vec<VecAccessRecord> =
            accesses.iter().copied().filter(|a| a.fn_idx == fid).collect();
        let fn_ivs: Vec<VecPtrIvInfo> = ivs.iter().copied().filter(|x| x.fn_idx == fid).collect();
        let fn_ends: Vec<VecEndPtrInfo> = ends.iter().copied().filter(|x| x.fn_idx == fid).collect();
        let base_map_opt = (fid == owner_fid).then_some(&owner_ptr_bases);

        match rewrite_vec_fn(f_mut, &plan, &fn_accesses, &fn_ivs, &fn_ends, base_map_opt) {
            Ok(n_rw) => total_rewritten += n_rw,
            Err(_) => {
                ok = false;
                break;
            }
        }
    }

    if ok {
        for &fid in &touched_fids {
            if let Some(f_chk) = fns[fid].as_ref()
                && f_chk.verify().is_err()
            {
                ok = false;
                break;
            }
        }
    }

    if !ok {
        for (fid, orig) in backups {
            fns[fid] = Some(orig);
        }
        return None;
    }

    Some((total_rewritten, ptr_init_val))
}

/// Traces back from an element pointer `ptr` inside `owner_fn` to the exact `Base` `Val` (`Ty::Ptr`)
/// dominating instruction `ii` in block `bid`.
fn find_base_ptr_for_access(
    f: &SsaFn,
    bid: BlockId,
    ii: usize,
    mut cur: Val,
    origins: &[Option<VecPtrOrigin>],
) -> Option<Val> {
    let b = &f.blocks[bid.index()];
    for _ in 0..8 {
        if origins[cur.index()] == Some(VecPtrOrigin::Base) && f.val_ty[cur.index()] == Ty::Ptr {
            return Some(cur);
        }
        let mut next: Option<Val> = None;
        for inst in b.insts[..ii].iter().rev() {
            if inst.dst() != Some(cur) {
                continue;
            }
            next = match *inst {
                Inst::Copy { src, .. } | Inst::Bitcast { src, .. } => Some(src),
                Inst::IntBinImm { lhs, .. } => Some(lhs),
                Inst::PtrIdx { base, .. } => Some(base),
                Inst::IntBin { lhs, rhs, .. } => {
                    if origins[lhs.index()].is_some() {
                        Some(lhs)
                    } else if origins[rhs.index()].is_some() {
                        Some(rhs)
                    } else {
                        None
                    }
                }
                _ => None,
            };
            break;
        }
        cur = next?;
    }
    None
}

/// Rewrites one function (`owner_fn` or closed-world callee) according to `plan`.
fn rewrite_vec_fn(
    f: &mut SsaFn,
    plan: &VecSplitPlan,
    accesses: &[VecAccessRecord],
    ivs: &[VecPtrIvInfo],
    ends: &[VecEndPtrInfo],
    owner_bases: Option<&BTreeMap<BlockId, Vec<(usize, Val)>>>,
) -> Result<usize, String> {
    // For callees, locate entry `Base` `Ty::Ptr` Val (`Param(Gpr(0))` or its entry `Bitcast(Ptr)`).
    let callee_base: Option<Val> = if owner_bases.is_none() {
        let p0 = f
            .params
            .iter()
            .find(|&&(r, _, _)| r == AbiReg::Gpr(0))
            .map(|&(_, _, v)| v)
            .ok_or_else(|| "missing Gpr(0) base param".to_string())?;
        if f.val_ty[p0.index()] == Ty::Ptr {
            Some(p0)
        } else {
            f.blocks[BlockId::ENTRY.index()]
                .insts
                .iter()
                .find_map(|inst| match *inst {
                    Inst::Bitcast { dst, dst_ty: Ty::Ptr, src } if src == p0 => Some(dst),
                    _ => None,
                })
        }
    } else {
        None
    };

    // 1. Rewrite pointer-IV steps in-place (0 index shifts) and adjust cold-plane IV init blocks.
    let mut iv_is_hot_map: BTreeMap<Val, bool> = BTreeMap::new();
    for iv in ivs {
        let is_hot = accesses
            .iter()
            .find(|a| matches!(a.kind, VecElemAccessKind::PtrIv { iv_phi } if iv_phi == iv.phi_val))
            .and_then(|a| {
                let (lo, hi) = a.byte_range();
                plan.map_access(lo, hi - lo).map(|(h, _)| h)
            })
            .unwrap_or(true);
        iv_is_hot_map.insert(iv.phi_val, is_hot);
        let new_stride = if is_hot { plan.hot_stride } else { plan.cold_stride } as u64;

        // If cold-plane IV, adjust phi init to `base + cold_base_off` in `iv.init_block`.
        if !is_hot {
            let pbase = emit_cold_base_in_block(f, iv.init_block, iv.init_val, plan.cold_base_off);
            let hdr = &mut f.blocks[iv.header.index()];
            if let Some(phi) = hdr.phis.iter_mut().find(|p| p.dst == iv.phi_val) {
                for (pb, pv) in &mut phi.args {
                    if *pb == iv.init_block && *pv == iv.init_val {
                        *pv = pbase;
                    }
                }
            }
        }
        // Rewrite step `p_next = p + orig_stride` -> `p + new_stride`.
        f.blocks[iv.step_block.index()].insts[iv.step_inst_idx] = Inst::IntBinImm {
            dst: iv.step_val,
            ty: Ty::Ptr,
            op: IntBinOp::Add,
            lhs: iv.phi_val,
            imm: new_stride,
        };
    }

    // 2. Rewrite every verified `Load`, `Store`, and `MemCpy` access in descending index order per block.
    let mut by_block: BTreeMap<BlockId, Vec<VecAccessRecord>> = BTreeMap::new();
    for &acc in accesses {
        by_block.entry(acc.block).or_default().push(acc);
    }

    let mut rewritten = 0usize;
    let whole_runs = plan.whole_elem_memcpy_runs();
    let orig_stride: u32 = plan.regions.iter().map(|r| r.size).sum();

    let emit_elem_ptr_for_plane = |f: &mut SsaFn,
                                   pre: &mut Vec<Inst>,
                                   bid: BlockId,
                                   acc: VecAccessRecord,
                                   is_hot: bool|
     -> Result<Val, String> {
        let plane_stride = if is_hot { plan.hot_stride } else { plan.cold_stride };
        match acc.kind {
            VecElemAccessKind::PtrIv { iv_phi } => Ok(iv_phi),
            _ => {
                let base_ptr = if let Some(bm) = owner_bases {
                    bm.get(&bid)
                        .and_then(|v| {
                            v.iter().find(|&&(ii, _)| ii == acc.inst_idx).map(|&(_, p)| p)
                        })
                        .ok_or_else(|| "missing owner base ptr".to_string())?
                } else {
                    callee_base.ok_or_else(|| "missing callee base ptr".to_string())?
                };
                Ok(match acc.kind {
                    VecElemAccessKind::PtrIv { iv_phi } => iv_phi,
                    VecElemAccessKind::BaseElem0 => {
                        if is_hot {
                            base_ptr
                        } else {
                            emit_add_u64_ptr(f, pre, base_ptr, plan.cold_base_off)
                        }
                    }
                    VecElemAccessKind::ConstElem { elem_idx } => {
                        let byte_off = (if is_hot { 0 } else { plan.cold_base_off })
                            .checked_add(
                                elem_idx.checked_mul(plane_stride as u64).ok_or("overflow")?,
                            )
                            .ok_or("overflow")?;
                        emit_add_u64_ptr(f, pre, base_ptr, byte_off)
                    }
                    VecElemAccessKind::Indexed { idx } => {
                        let pbase = if is_hot {
                            base_ptr
                        } else {
                            emit_add_u64_ptr(f, pre, base_ptr, plan.cold_base_off)
                        };
                        emit_plane_elem_addr(f, pre, pbase, idx, plane_stride)
                    }
                })
            }
        }
    };

    for (bid, mut list) in by_block {
        list.sort_by(|a, b| b.inst_idx.cmp(&a.inst_idx));
        for acc in list {
            let (lo, hi) = acc.byte_range();
            let ii = acc.inst_idx;

            // Whole-element init `MemCpy(dst=elem+0, src=tmp, len=orig_stride)` splits cleanly across
            // the coalesced hot/cold runs in `whole_runs`, preserving every byte bit-for-bit!
            if matches!(acc.op, VecAccessOp::MemCpyDst { off: 0, len } if len == orig_stride)
                && acc.is_init_store
                && plan.map_access(lo, hi - lo).is_none()
            {
                let Inst::MemCpy { src, .. } = f.blocks[bid.index()].insts[ii] else {
                    return Err("expected MemCpy at whole-elem split site".to_string());
                };
                let mut repl_insts = Vec::new();
                let mut hot_elem: Option<Val> = None;
                let mut cold_elem: Option<Val> = None;
                for &(orig_off, run_len, is_hot, plane_off) in &whole_runs {
                    let elem_ptr = if is_hot {
                        match hot_elem {
                            Some(p) => p,
                            None => {
                                let p = emit_elem_ptr_for_plane(f, &mut repl_insts, bid, acc, true)?;
                                hot_elem = Some(p);
                                p
                            }
                        }
                    } else {
                        match cold_elem {
                            Some(p) => p,
                            None => {
                                let p = emit_elem_ptr_for_plane(f, &mut repl_insts, bid, acc, false)?;
                                cold_elem = Some(p);
                                p
                            }
                        }
                    };
                    let dst_run = emit_add_u64_ptr(f, &mut repl_insts, elem_ptr, plane_off as u64);
                    let src_run = emit_add_u64_ptr(f, &mut repl_insts, src, orig_off as u64);
                    repl_insts.push(Inst::MemCpy { dst: dst_run, src: src_run, len: run_len });
                }
                f.blocks[bid.index()].insts.splice(ii..=ii, repl_insts);
                rewritten += 1;
                continue;
            }

            let (is_hot, new_off) = plan
                .map_access(lo, hi - lo)
                .ok_or_else(|| "access outside split plan".to_string())?;
            let mut pre = Vec::new();
            let new_ptr = emit_elem_ptr_for_plane(f, &mut pre, bid, acc, is_hot)?;

            // For `MemCpy`, fold `new_off` directly into `dst` pointer since `MemCpy` has no `off` field.
            let final_ptr = if acc.is_memcpy() && new_off != 0 {
                emit_add_u64_ptr(f, &mut pre, new_ptr, new_off as u64)
            } else {
                new_ptr
            };

            let blk = &mut f.blocks[bid.index()];
            match &mut blk.insts[ii] {
                Inst::Load { ptr, off, .. } => {
                    *ptr = final_ptr;
                    *off = new_off as i32;
                    rewritten += 1;
                }
                Inst::Store { ptr, off, .. } => {
                    *ptr = final_ptr;
                    *off = new_off as i32;
                    rewritten += 1;
                }
                Inst::LoadIdx { dst, ty, .. } => {
                    let (d, t) = (*dst, *ty);
                    blk.insts[ii] = Inst::Load { dst: d, ty: t, ptr: final_ptr, off: new_off as i32 };
                    rewritten += 1;
                }
                Inst::StoreIdx { ty, val, .. } => {
                    let (t, v) = (*ty, *val);
                    blk.insts[ii] = Inst::Store { ty: t, ptr: final_ptr, off: new_off as i32, val: v };
                    rewritten += 1;
                }
                Inst::MemCpy { dst, .. } => {
                    *dst = final_ptr;
                    rewritten += 1;
                }
                _ => return Err("unexpected instruction at rewrite site".to_string()),
            }
            if !pre.is_empty() {
                blk.insts.splice(ii..ii, pre);
            }
        }
    }

    // 3. Rewrite loop end-pointers AFTER access rewrites (located by `ep.val`, 100% shift-proof).
    if !ivs.is_empty() {
        let is_hot = *iv_is_hot_map.values().next().unwrap_or(&true);
        let new_stride = if is_hot { plan.hot_stride } else { plan.cold_stride };
        for ep in ends {
            let base_ptr = if ep.base_ptr.is_valid() {
                ep.base_ptr
            } else {
                callee_base.ok_or_else(|| "missing callee base ptr".to_string())?
            };
            let mut repl = Vec::new();
            let pbase = if is_hot {
                base_ptr
            } else {
                emit_add_u64_ptr(f, &mut repl, base_ptr, plan.cold_base_off)
            };
            let new_end = if let Some(lv) = ep.len_val {
                emit_plane_elem_addr(f, &mut repl, pbase, lv, new_stride)
            } else {
                let bytes = ep.const_elems.checked_mul(new_stride as u64).ok_or("overflow")?;
                emit_add_u64_ptr(f, &mut repl, pbase, bytes)
            };
            repl.push(Inst::Copy { dst: ep.val, ty: Ty::Ptr, src: new_end });
            let blk = &mut f.blocks[ep.block.index()];
            if let Some(pos) = blk.insts.iter().position(|i| i.dst() == Some(ep.val)) {
                blk.insts.splice(pos..=pos, repl);
            }
        }
    }

    prune_dead_pure_insts(f, &[]);
    Ok(rewritten)
}

fn emit_add_u64_ptr(f: &mut SsaFn, out: &mut Vec<Inst>, base: Val, byte_off: u64) -> Val {
    if byte_off == 0 {
        return base;
    }
    let dst = f.new_val(Ty::Ptr);
    if byte_off <= i32::MAX as u64 {
        out.push(Inst::IntBinImm {
            dst,
            ty: Ty::Ptr,
            op: IntBinOp::Add,
            lhs: base,
            imm: byte_off,
        });
    } else {
        let c = f.new_val(Ty::I64);
        out.push(Inst::Const { dst: c, ty: Ty::I64, val: byte_off });
        out.push(Inst::IntBin { dst, ty: Ty::Ptr, op: IntBinOp::Add, lhs: base, rhs: c });
    }
    dst
}

fn emit_cold_base_in_block(f: &mut SsaFn, bid: BlockId, base: Val, byte_off: u64) -> Val {
    let mut pre = Vec::new();
    let dst = emit_add_u64_ptr(f, &mut pre, base, byte_off);
    f.blocks[bid.index()].insts.extend(pre);
    dst
}

/// Whole-module `P2-2 (I-04b)` Fat-LTO pass: discovers closed-world fixed-capacity `Vec<T>`
/// containers (`stride >= 32 B`, `cap >= 64`), proves zero escape across the module via formal
/// provenance verification, and rewrites hot/cold fields into a single cache-line-dense
/// `[hot_array | cold_array]` split allocation.
///
/// Active by default at `-O3`+; disabled via `CONCORDE_NO_DATA_TRANSMUTE=1`.
pub fn run_module(
    fns: &mut [Option<SsaFn>],
    m: &ModuleBuf,
    opt_mode: u8,
    fn_attrs: Option<&[FnAttrs]>,
) -> TransmuteStats {
    let _ = fn_attrs;
    let mut stats = TransmuteStats::default();
    if opt_mode < 3 || data_transmute_disabled() {
        return stats;
    }
    let alloc_syms = AllocSyms::from_module(m);
    if alloc_syms.is_empty() {
        return stats;
    }

    // Fast pre-check: collect candidate closed-world containers across non-cold functions:
    // (1) 24-byte `Vec<T>` slots, (2) 16-byte `Box<[T]>` slots, and (3) pure-SSA `alloc`/`alloc_zeroed`
    // splat-arrays / SROA'd `Box<[T]>` buffers.
    let mut slot_cands: Vec<(usize, OwnerContainerRoot)> = Vec::new();
    let mut direct_cands: Vec<(usize, Val)> = Vec::new();
    for (fid, slot_opt) in fns.iter().enumerate() {
        let Some(f) = slot_opt.as_ref() else {
            continue;
        };
        if f.is_cold {
            continue;
        }
        let mut stored_in_container_slot: Vec<Val> = Vec::new();
        for (si, s) in f.slots.iter().enumerate() {
            if !s.dead && s.size == 24 {
                slot_cands.push((fid, OwnerContainerRoot::VecSlot(SlotId(si as u32))));
            } else if !s.dead && s.size == 16 {
                slot_cands.push((fid, OwnerContainerRoot::BoxSliceSlot(SlotId(si as u32))));
            }
        }
        for b in &f.blocks {
            for inst in &b.insts {
                if let Inst::SlotStore { slot, off, val, .. } = *inst {
                    let sz = f.slots[slot.index()].size;
                    if (sz == 24 && matches!(off, 0 | 8 | 16)) || (sz == 16 && matches!(off, 0 | 8)) {
                        stored_in_container_slot.push(val);
                    }
                }
            }
        }
        for b in &f.blocks {
            for inst in &b.insts {
                if let Inst::Call(ci) = inst
                    && alloc_syms.is_alloc(ci.target)
                    && let Some(&(_, _, rv)) = ci.rets.first()
                    && !stored_in_container_slot.contains(&rv)
                {
                    direct_cands.push((fid, rv));
                }
            }
        }
    }
    if slot_cands.is_empty() && direct_cands.is_empty() {
        return stats;
    }

    let (non_exclusive, direct_calls) = scan_module_call_exclusivity(fns, m);
    let mut claimed_ptrs: Vec<(usize, Val)> = Vec::new();
    for (owner_fid, root) in slot_cands {
        stats.candidates_checked += 1;
        if let Some((n_rw, ptr_v)) = try_transmute_closed_world_container(
            fns,
            owner_fid,
            root,
            &alloc_syms,
            &non_exclusive,
            &direct_calls,
        ) {
            stats.certified_hot_cold += 1;
            stats.accesses_rewritten += n_rw;
            claimed_ptrs.push((owner_fid, ptr_v));
        } else {
            stats.rejected += 1;
        }
    }
    for (owner_fid, ptr_v) in direct_cands {
        if claimed_ptrs.contains(&(owner_fid, ptr_v)) {
            continue;
        }
        stats.candidates_checked += 1;
        if let Some((n_rw, _)) = try_transmute_closed_world_container(
            fns,
            owner_fid,
            OwnerContainerRoot::DirectAlloc(ptr_v),
            &alloc_syms,
            &non_exclusive,
            &direct_calls,
        ) {
            stats.certified_hot_cold += 1;
            stats.accesses_rewritten += n_rw;
        } else {
            stats.rejected += 1;
        }
    }
    stats
}

// ============================================================================
// Tests: 8 Hostile Negative Escape Tests + Functional Differential + Live M5 JIT Benchmark
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::CallInfo;
    use concorde_codegen::ir::{Caps, ModuleBuf, NativeFn};
    use concorde_codegen::jit::{JitConfig, JitImage};

    /// Standard 128-byte struct model: 2 hot `u64` fields (`key@0`, `weight@8`) +
    /// 14 cold `u64` fields (`cold_0@16 .. cold_13@120`).
    fn layout_128b_2hot_14cold() -> StructLayoutModel {
        let mut fields = vec![
            FieldDesc::scalar("key", 0, Ty::I64),
            FieldDesc::scalar("weight", 8, Ty::I64),
        ];
        const COLD_NAMES: [&str; 14] = [
            "cold_0", "cold_1", "cold_2", "cold_3", "cold_4", "cold_5", "cold_6", "cold_7",
            "cold_8", "cold_9", "cold_10", "cold_11", "cold_12", "cold_13",
        ];
        for (i, &name) in COLD_NAMES.iter().enumerate() {
            fields.push(FieldDesc::scalar(name, 16 + (i as u32) * 8, Ty::I64));
        }
        StructLayoutModel {
            stride: 128,
            align: 8,
            repr_c: false,
            repr_packed: false,
            has_size_of_reflection: false,
            has_ffi_boundary: false,
            has_transmute: false,
            fields,
        }
    }

    /// Standard 64-byte struct model: 1 hot `u64` (`key@0`) + 7 cold `u64` fields (`@8..64`).
    fn layout_64b_1hot_7cold() -> StructLayoutModel {
        StructLayoutModel {
            stride: 64,
            align: 8,
            repr_c: false,
            repr_packed: false,
            has_size_of_reflection: false,
            has_ffi_boundary: false,
            has_transmute: false,
            fields: vec![
                FieldDesc::scalar("key", 0, Ty::I64),
                FieldDesc::scalar("c1", 8, Ty::I64),
                FieldDesc::scalar("c2", 16, Ty::I64),
                FieldDesc::scalar("c3", 24, Ty::I64),
                FieldDesc::scalar("c4", 32, Ty::I64),
                FieldDesc::scalar("c5", 40, Ty::I64),
                FieldDesc::scalar("c6", 48, Ty::I64),
                FieldDesc::scalar("c7", 56, Ty::I64),
            ],
        }
    }

    /// Builds an indexed-loop AoS scan function:
    /// `fn scan_128b(base: *const S128, n: u64) -> u64`:
    /// sums `(elem.key ^ (elem.weight * 3))` across `0..n`, plus a cold epilogue read of
    /// `base[0].cold_0` outside the loop (giving `10×` hot/cold skew: loop depth 1 vs depth 0!).
    fn build_indexed_128b_scan_fn(include_cold_epilogue: bool) -> (SsaFn, Val, Val) {
        let mut f = SsaFn::new(0, "scan_128b_indexed".to_string());
        let bb_entry = f.new_block();
        let bb_hdr = f.new_block();
        let bb_body = f.new_block();
        let bb_exit = f.new_block();

        let p_base = f.new_val(Ty::Ptr);
        let p_len = f.new_val(Ty::I64);
        let c_zero = f.new_val(Ty::I64);
        let c_one = f.new_val(Ty::I64);
        f.params.push((AbiReg::Gpr(0), Ty::Ptr, p_base));
        f.params.push((AbiReg::Gpr(1), Ty::I64, p_len));

        let b0 = &mut f.blocks[bb_entry.index()];
        b0.insts.push(Inst::Param { dst: p_base, ty: Ty::Ptr, reg: AbiReg::Gpr(0) });
        b0.insts.push(Inst::Param { dst: p_len, ty: Ty::I64, reg: AbiReg::Gpr(1) });
        b0.insts.push(Inst::Const { dst: c_zero, ty: Ty::I64, val: 0 });
        b0.insts.push(Inst::Const { dst: c_one, ty: Ty::I64, val: 1 });
        b0.term = Terminator::Jump(bb_hdr);

        let i_phi = f.new_val(Ty::I64);
        let acc_phi = f.new_val(Ty::I64);
        let i_next = f.new_val(Ty::I64);
        let acc_next = f.new_val(Ty::I64);

        let bh = &mut f.blocks[bb_hdr.index()];
        bh.phis.push(Phi {
            dst: i_phi,
            ty: Ty::I64,
            args: vec![(bb_entry, c_zero), (bb_body, i_next)],
        });
        bh.phis.push(Phi {
            dst: acc_phi,
            ty: Ty::I64,
            args: vec![(bb_entry, c_zero), (bb_body, acc_next)],
        });
        bh.term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: i_phi,
            rhs: p_len,
            then_bb: bb_body,
            else_bb: bb_exit,
        };

        let byte_off = f.new_val(Ty::I64);
        let elem_ptr = f.new_val(Ty::Ptr);
        let k_val = f.new_val(Ty::I64);
        let w_val = f.new_val(Ty::I64);
        let w_mul3 = f.new_val(Ty::I64);
        let mixed = f.new_val(Ty::I64);

        let bb = &mut f.blocks[bb_body.index()];
        bb.insts.push(Inst::IntBinImm {
            dst: byte_off,
            ty: Ty::I64,
            op: IntBinOp::Shl,
            lhs: i_phi,
            imm: 7, // * 128
        });
        bb.insts.push(Inst::IntBin {
            dst: elem_ptr,
            ty: Ty::Ptr,
            op: IntBinOp::Add,
            lhs: p_base,
            rhs: byte_off,
        });
        bb.insts.push(Inst::Load { dst: k_val, ty: Ty::I64, ptr: elem_ptr, off: 0 });
        bb.insts.push(Inst::Load { dst: w_val, ty: Ty::I64, ptr: elem_ptr, off: 8 });
        bb.insts.push(Inst::IntBinImm {
            dst: w_mul3,
            ty: Ty::I64,
            op: IntBinOp::Mul,
            lhs: w_val,
            imm: 3,
        });
        bb.insts.push(Inst::IntBin {
            dst: mixed,
            ty: Ty::I64,
            op: IntBinOp::Xor,
            lhs: k_val,
            rhs: w_mul3,
        });
        bb.insts.push(Inst::IntBin {
            dst: acc_next,
            ty: Ty::I64,
            op: IntBinOp::Add,
            lhs: acc_phi,
            rhs: mixed,
        });
        bb.insts.push(Inst::IntBin {
            dst: i_next,
            ty: Ty::I64,
            op: IntBinOp::Add,
            lhs: i_phi,
            rhs: c_one,
        });
        bb.term = Terminator::Jump(bb_hdr);

        if include_cold_epilogue {
            let cold_v = f.new_val(Ty::I64);
            let final_v = f.new_val(Ty::I64);
            let be = &mut f.blocks[bb_exit.index()];
            be.insts.push(Inst::Load { dst: cold_v, ty: Ty::I64, ptr: p_base, off: 16 });
            be.insts.push(Inst::IntBin {
                dst: final_v,
                ty: Ty::I64,
                op: IntBinOp::Add,
                lhs: acc_phi,
                rhs: cold_v,
            });
            be.term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, final_v)]);
        } else {
            f.blocks[bb_exit.index()].term =
                Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc_phi)]);
        }

        f.verify().expect("valid initial SSA");
        (f, p_base, p_len)
    }

    /// Builds a strength-reduced pointer-IV AoS scan (`p += stride; while p < end`) summing `key@0`.
    fn build_ptr_iv_scan_fn(stride: u64) -> (SsaFn, Val, Val) {
        let mut f = SsaFn::new(1, format!("scan_{stride}b_ptr_iv"));
        let bb_entry = f.new_block();
        let bb_hdr = f.new_block();
        let bb_body = f.new_block();
        let bb_exit = f.new_block();

        let p_base = f.new_val(Ty::Ptr);
        let p_len = f.new_val(Ty::I64);
        let c_zero = f.new_val(Ty::I64);
        let len_bytes = f.new_val(Ty::I64);
        let p_end = f.new_val(Ty::Ptr);
        f.params.push((AbiReg::Gpr(0), Ty::Ptr, p_base));
        f.params.push((AbiReg::Gpr(1), Ty::I64, p_len));

        let b0 = &mut f.blocks[bb_entry.index()];
        b0.insts.push(Inst::Param { dst: p_base, ty: Ty::Ptr, reg: AbiReg::Gpr(0) });
        b0.insts.push(Inst::Param { dst: p_len, ty: Ty::I64, reg: AbiReg::Gpr(1) });
        b0.insts.push(Inst::Const { dst: c_zero, ty: Ty::I64, val: 0 });
        b0.insts.push(Inst::IntBinImm {
            dst: len_bytes,
            ty: Ty::I64,
            op: IntBinOp::Mul,
            lhs: p_len,
            imm: stride,
        });
        b0.insts.push(Inst::IntBin {
            dst: p_end,
            ty: Ty::Ptr,
            op: IntBinOp::Add,
            lhs: p_base,
            rhs: len_bytes,
        });
        b0.term = Terminator::Jump(bb_hdr);

        let p_phi = f.new_val(Ty::Ptr);
        let acc_phi = f.new_val(Ty::I64);
        let p_next = f.new_val(Ty::Ptr);
        let acc_next = f.new_val(Ty::I64);

        let bh = &mut f.blocks[bb_hdr.index()];
        bh.phis.push(Phi {
            dst: p_phi,
            ty: Ty::Ptr,
            args: vec![(bb_entry, p_base), (bb_body, p_next)],
        });
        bh.phis.push(Phi {
            dst: acc_phi,
            ty: Ty::I64,
            args: vec![(bb_entry, c_zero), (bb_body, acc_next)],
        });
        bh.term = Terminator::BrICmp {
            ty: Ty::Ptr,
            op: ICmpOp::ULt,
            lhs: p_phi,
            rhs: p_end,
            then_bb: bb_body,
            else_bb: bb_exit,
        };

        let k_val = f.new_val(Ty::I64);
        let bb = &mut f.blocks[bb_body.index()];
        bb.insts.push(Inst::Load { dst: k_val, ty: Ty::I64, ptr: p_phi, off: 0 });
        bb.insts.push(Inst::IntBin {
            dst: acc_next,
            ty: Ty::I64,
            op: IntBinOp::Add,
            lhs: acc_phi,
            rhs: k_val,
        });
        bb.insts.push(Inst::IntBinImm {
            dst: p_next,
            ty: Ty::Ptr,
            op: IntBinOp::Add,
            lhs: p_phi,
            imm: stride,
        });
        bb.term = Terminator::Jump(bb_hdr);

        f.blocks[bb_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc_phi)]);
        f.verify().expect("valid pointer-IV SSA");
        (f, p_base, p_len)
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn jit_load_natives(fns: Vec<(&str, NativeFn)>) -> JitImage {
        let ctx = concorde_gpu::MetalContext::host_only();
        let n = fns.len();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 8, funcs: n.max(1), blocks: n.max(1) })
            .expect("ModuleBuf::new");
        m.n_funcs = n;
        for (i, (name, nf)) in fns.into_iter().enumerate() {
            m.names.push(name.into());
            m.exports.push((name.into(), i as u32));
            m.native_fns.push(Some(nf));
        }
        JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() })
            .expect("JitImage::load")
    }

    // ========================================================================
    // 8 Hostile Negative Soundness Tests
    // ========================================================================

    #[test]
    fn neg_01_rejects_repr_c_and_repr_packed() {
        let (f, base, len) = build_indexed_128b_scan_fn(true);
        let mut l_c = layout_128b_2hot_14cold();
        l_c.repr_c = true;
        let spec_c = ContainerSpec {
            root: ContainerRoot::Param { base, len },
            layout: l_c,
            prefer_full_soa: false,
        };
        assert_eq!(verify_container_provenance(&f, &spec_c, None).unwrap_err(), EscapeReason::ReprCOrPacked);

        let mut l_p = layout_128b_2hot_14cold();
        l_p.repr_packed = true;
        let spec_p = ContainerSpec {
            root: ContainerRoot::Param { base, len },
            layout: l_p,
            prefer_full_soa: false,
        };
        assert_eq!(verify_container_provenance(&f, &spec_p, None).unwrap_err(), EscapeReason::ReprCOrPacked);
    }

    #[test]
    fn neg_02_rejects_ffi_external_call_and_exported_fn_escape() {
        // Case A: container pointer passed to `CallTarget::Ext`.
        let (mut f, base, len) = build_indexed_128b_scan_fn(false);
        f.blocks[BlockId::ENTRY.index()].insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Ext(0),
            args: vec![(AbiReg::Gpr(0), Ty::Ptr, base)],
            rets: vec![],
            lpad: None,
            lpad_catch: false,
        })));
        f.verify().unwrap();
        let spec = ContainerSpec {
            root: ContainerRoot::Param { base, len },
            layout: layout_128b_2hot_14cold(),
            prefer_full_soa: false,
        };
        assert_eq!(
            verify_container_provenance(&f, &spec, None).unwrap_err(),
            EscapeReason::FfiOrExportEscape
        );

        // Case B: function itself is exported (`#[no_mangle]` / public ABI).
        let (mut f_exp, base2, len2) = build_indexed_128b_scan_fn(false);
        f_exp.is_exported = true;
        let spec2 = ContainerSpec {
            root: ContainerRoot::Param { base: base2, len: len2 },
            layout: layout_128b_2hot_14cold(),
            prefer_full_soa: false,
        };
        assert_eq!(
            verify_container_provenance(&f_exp, &spec2, None).unwrap_err(),
            EscapeReason::FfiOrExportEscape
        );
    }

    #[test]
    fn neg_03_rejects_raw_ptr_cast_ptr_as_usize() {
        let (mut f, base, len) = build_indexed_128b_scan_fn(false);
        let addr_int = f.new_val(Ty::I64);
        f.blocks[BlockId::ENTRY.index()].insts.push(Inst::Bitcast {
            dst: addr_int,
            dst_ty: Ty::I64,
            src: base,
        });
        f.verify().unwrap();
        let spec = ContainerSpec {
            root: ContainerRoot::Param { base, len },
            layout: layout_128b_2hot_14cold(),
            prefer_full_soa: false,
        };
        assert_eq!(
            verify_container_provenance(&f, &spec, None).unwrap_err(),
            EscapeReason::RawPtrCastOrIntEscape
        );
    }

    #[test]
    fn neg_04_rejects_slice_or_elem_ptr_escape_to_return_or_store() {
        // Case A: returning an element pointer (`&T`) escapes internal layout!
        let mut f_ret = SsaFn::new(10, "leak_elem_ref".to_string());
        let b0 = f_ret.new_block();
        let p_base = f_ret.new_val(Ty::Ptr);
        let p_len = f_ret.new_val(Ty::I64);
        let k_val = f_ret.new_val(Ty::I64);
        let elem_ptr = f_ret.new_val(Ty::Ptr);
        f_ret.params.push((AbiReg::Gpr(0), Ty::Ptr, p_base));
        f_ret.params.push((AbiReg::Gpr(1), Ty::I64, p_len));
        let blk = &mut f_ret.blocks[b0.index()];
        blk.insts.push(Inst::Param { dst: p_base, ty: Ty::Ptr, reg: AbiReg::Gpr(0) });
        blk.insts.push(Inst::Param { dst: p_len, ty: Ty::I64, reg: AbiReg::Gpr(1) });
        blk.insts.push(Inst::Load { dst: k_val, ty: Ty::I64, ptr: p_base, off: 0 });
        blk.insts.push(Inst::IntBinImm {
            dst: elem_ptr,
            ty: Ty::Ptr,
            op: IntBinOp::Add,
            lhs: p_base,
            imm: 128,
        });
        blk.term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, elem_ptr)]);
        f_ret.verify().unwrap();

        let spec = ContainerSpec {
            root: ContainerRoot::Param { base: p_base, len: p_len },
            layout: layout_128b_2hot_14cold(),
            prefer_full_soa: false,
        };
        assert_eq!(
            verify_container_provenance(&f_ret, &spec, None).unwrap_err(),
            EscapeReason::RawPtrCastOrIntEscape
        );

        // Case B: storing the base pointer into an external out-pointer (`&[T]` escape).
        let (mut f_store, base2, len2) = build_indexed_128b_scan_fn(false);
        let out_ptr = f_store.new_val(Ty::Ptr);
        f_store.params.push((AbiReg::Gpr(2), Ty::Ptr, out_ptr));
        let e = &mut f_store.blocks[BlockId::ENTRY.index()];
        e.insts.insert(2, Inst::Param { dst: out_ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(2) });
        e.insts.push(Inst::Store { ty: Ty::Ptr, ptr: out_ptr, off: 0, val: base2 });
        f_store.verify().unwrap();
        let spec2 = ContainerSpec {
            root: ContainerRoot::Param { base: base2, len: len2 },
            layout: layout_128b_2hot_14cold(),
            prefer_full_soa: false,
        };
        assert_eq!(
            verify_container_provenance(&f_store, &spec2, None).unwrap_err(),
            EscapeReason::RawPtrCastOrIntEscape
        );
    }

    #[test]
    fn neg_05_rejects_transmute_and_straddling_cross_field_load() {
        // Case A: explicit `has_transmute` flag.
        let (f, base, len) = build_indexed_128b_scan_fn(false);
        let mut l_t = layout_128b_2hot_14cold();
        l_t.has_transmute = true;
        let spec_t = ContainerSpec {
            root: ContainerRoot::Param { base, len },
            layout: l_t,
            prefer_full_soa: false,
        };
        assert_eq!(
            verify_container_provenance(&f, &spec_t, None).unwrap_err(),
            EscapeReason::TransmuteOrOpaqueMemOp
        );

        // Case B: straddling 8-byte load at offset 4 (crossing `key@0..8` and `weight@8..16`!).
        let (mut f_strad, base2, len2) = build_indexed_128b_scan_fn(false);
        let bad = f_strad.new_val(Ty::I64);
        f_strad.blocks[BlockId::ENTRY.index()].insts.push(Inst::Load {
            dst: bad,
            ty: Ty::I64,
            ptr: base2,
            off: 4,
        });
        f_strad.verify().unwrap();
        let spec2 = ContainerSpec {
            root: ContainerRoot::Param { base: base2, len: len2 },
            layout: layout_128b_2hot_14cold(),
            prefer_full_soa: false,
        };
        assert_eq!(
            verify_container_provenance(&f_strad, &spec2, None).unwrap_err(),
            EscapeReason::TransmuteOrOpaqueMemOp
        );
    }

    #[test]
    fn neg_06_rejects_size_of_align_of_reflection() {
        let (f, base, len) = build_indexed_128b_scan_fn(false);
        let mut layout = layout_128b_2hot_14cold();
        layout.has_size_of_reflection = true;
        let spec = ContainerSpec {
            root: ContainerRoot::Param { base, len },
            layout,
            prefer_full_soa: false,
        };
        assert_eq!(
            verify_container_provenance(&f, &spec, None).unwrap_err(),
            EscapeReason::SizeOfAlignOfReflection
        );
    }

    #[test]
    fn neg_07_rejects_atomic_cross_thread_access() {
        let (mut f, base, len) = build_indexed_128b_scan_fn(false);
        let av = f.new_val(Ty::I64);
        f.blocks[BlockId::ENTRY.index()].insts.push(Inst::AtomicLoad {
            dst: av,
            ty: Ty::I64,
            ord: crate::ir::AtomicOrd::Acquire,
            ptr: base,
        });
        f.verify().unwrap();
        let spec = ContainerSpec {
            root: ContainerRoot::Param { base, len },
            layout: layout_128b_2hot_14cold(),
            prefer_full_soa: false,
        };
        assert_eq!(
            verify_container_provenance(&f, &spec, None).unwrap_err(),
            EscapeReason::AtomicOrThreadEscape
        );
    }

    #[test]
    fn neg_08_rejects_low_skew_and_small_struct() {
        // Case A: tiny 16B struct (< MIN_SPLIT_STRIDE = 32).
        let (f, base, len) = build_indexed_128b_scan_fn(false);
        let small = StructLayoutModel {
            stride: 16,
            align: 8,
            repr_c: false,
            repr_packed: false,
            has_size_of_reflection: false,
            has_ffi_boundary: false,
            has_transmute: false,
            fields: vec![
                FieldDesc::scalar("a", 0, Ty::I64),
                FieldDesc::scalar("b", 8, Ty::I64),
            ],
        };
        let spec_small = ContainerSpec {
            root: ContainerRoot::Param { base, len },
            layout: small,
            prefer_full_soa: false,
        };
        assert_eq!(
            verify_container_provenance(&f, &spec_small, None).unwrap_err(),
            EscapeReason::StructTooSmall { stride: 16 }
        );

        // Case B: ALL fields accessed equally inside the same loop (skew = 1.0 < 4.0!).
        let mut f_eq = SsaFn::new(20, "equal_heat_32b".to_string());
        let b0 = f_eq.new_block();
        let p_base = f_eq.new_val(Ty::Ptr);
        let p_len = f_eq.new_val(Ty::I64);
        f_eq.params.push((AbiReg::Gpr(0), Ty::Ptr, p_base));
        f_eq.params.push((AbiReg::Gpr(1), Ty::I64, p_len));
        let v0 = f_eq.new_val(Ty::I64);
        let v1 = f_eq.new_val(Ty::I64);
        let v2 = f_eq.new_val(Ty::I64);
        let v3 = f_eq.new_val(Ty::I64);
        let s0 = f_eq.new_val(Ty::I64);
        let s1 = f_eq.new_val(Ty::I64);
        let s2 = f_eq.new_val(Ty::I64);
        let blk = &mut f_eq.blocks[b0.index()];
        blk.insts.push(Inst::Param { dst: p_base, ty: Ty::Ptr, reg: AbiReg::Gpr(0) });
        blk.insts.push(Inst::Param { dst: p_len, ty: Ty::I64, reg: AbiReg::Gpr(1) });
        blk.insts.push(Inst::Load { dst: v0, ty: Ty::I64, ptr: p_base, off: 0 });
        blk.insts.push(Inst::Load { dst: v1, ty: Ty::I64, ptr: p_base, off: 8 });
        blk.insts.push(Inst::Load { dst: v2, ty: Ty::I64, ptr: p_base, off: 16 });
        blk.insts.push(Inst::Load { dst: v3, ty: Ty::I64, ptr: p_base, off: 24 });
        blk.insts.push(Inst::IntBin { dst: s0, ty: Ty::I64, op: IntBinOp::Add, lhs: v0, rhs: v1 });
        blk.insts.push(Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: v2, rhs: v3 });
        blk.insts.push(Inst::IntBin { dst: s2, ty: Ty::I64, op: IntBinOp::Add, lhs: s0, rhs: s1 });
        blk.term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s2)]);
        f_eq.verify().unwrap();

        let l32 = StructLayoutModel {
            stride: 32,
            align: 8,
            repr_c: false,
            repr_packed: false,
            has_size_of_reflection: false,
            has_ffi_boundary: false,
            has_transmute: false,
            fields: vec![
                FieldDesc::scalar("f0", 0, Ty::I64),
                FieldDesc::scalar("f1", 8, Ty::I64),
                FieldDesc::scalar("f2", 16, Ty::I64),
                FieldDesc::scalar("f3", 24, Ty::I64),
            ],
        };
        let spec_eq = ContainerSpec {
            root: ContainerRoot::Param { base: p_base, len: p_len },
            layout: l32,
            prefer_full_soa: false,
        };
        assert!(matches!(
            verify_container_provenance(&f_eq, &spec_eq, None),
            Err(EscapeReason::InsufficientHotColdSkew { .. })
        ));
    }

    // ========================================================================
    // Positive Functional & Differential SSA Tests
    // ========================================================================

    #[test]
    fn pos_hot_cold_split_128b_with_cold_epilogue_and_pack_unpack_roundtrip() {
        let (mut f, base, len) = build_indexed_128b_scan_fn(true);
        let layout = layout_128b_2hot_14cold();
        let spec = ContainerSpec {
            root: ContainerRoot::Param { base, len },
            layout: layout.clone(),
            prefer_full_soa: false,
        };

        let cert = transmute_fn(&mut f, &spec, None).expect("must certify and split 128B struct");
        assert_eq!(cert.plan.mode, TransmuteMode::HotColdSplit);
        assert_eq!(cert.plan.planes.len(), 2);
        assert_eq!(cert.plan.planes[0].stride, 16, "2 hot u64s must pack into 16B hot plane!");
        assert_eq!(cert.plan.planes[1].stride, 112, "14 cold u64s must pack into 112B cold plane!");
        assert_eq!(cert.hot_accesses, 2);
        assert_eq!(cert.cold_accesses, 1);
        assert!((cert.plan.cache_line_reduction() - 8.0).abs() < 1e-6);
        f.verify().expect("transformed HotColdSplit SSA must verify");

        // Verify bit-exact pack <-> unpack round-trip on 64 elements.
        let n = 64usize;
        let mut aos = vec![0u8; n * 128];
        for (i, byte) in aos.iter_mut().enumerate() {
            *byte = ((i.wrapping_mul(37)) ^ (i >> 3)) as u8;
        }
        let packed = cert.plan.pack_aos(&layout, &aos, n);
        assert_eq!(packed.len(), n * 128);
        let unpacked = cert.plan.unpack_to_aos(&layout, &packed, n);
        assert_eq!(aos, unpacked, "AoS <-> HotColdSplit pack/unpack must be 100% bit-exact!");
    }

    #[test]
    fn pos_full_soa_64b_pointer_iv_loop_transforms_stride_64_to_8() {
        let (mut f, base, len) = build_ptr_iv_scan_fn(64);
        let layout = layout_64b_1hot_7cold();
        let spec = ContainerSpec {
            root: ContainerRoot::Param { base, len },
            layout,
            prefer_full_soa: true,
        };

        let cert = transmute_fn(&mut f, &spec, None).expect("must certify pointer-IV FullSoA");
        assert_eq!(cert.plan.mode, TransmuteMode::FullSoA);
        assert_eq!(cert.plan.planes[0].stride, 8, "hot u64 plane must shrink 64B -> 8B!");
        assert!((cert.plan.cache_line_reduction() - 8.0).abs() < 1e-6);
        f.verify().expect("transformed FullSoA pointer-IV SSA must verify");

        // Confirm pointer-IV step was rewritten from `imm: 64` to `imm: 8`!
        let has_step_8 = f.blocks.iter().any(|b| {
            b.insts.iter().any(|inst| {
                matches!(
                    inst,
                    Inst::IntBinImm { ty: Ty::Ptr, op: IntBinOp::Add, imm: 8, .. }
                )
            })
        });
        assert!(has_step_8, "pointer-IV latch step must be rewritten to +8 bytes!");
    }

    #[test]
    fn pos_module_driver_aggregates_stats_cleanly() {
        let (f_ok, base_ok, len_ok) = build_indexed_128b_scan_fn(true);
        let (f_bad, base_bad, len_bad) = build_indexed_128b_scan_fn(false);
        let mut bad_layout = layout_128b_2hot_14cold();
        bad_layout.repr_c = true;

        let mut fns = vec![Some(f_ok), Some(f_bad)];
        let specs = vec![
            (
                0,
                ContainerSpec {
                    root: ContainerRoot::Param { base: base_ok, len: len_ok },
                    layout: layout_128b_2hot_14cold(),
                    prefer_full_soa: false,
                },
            ),
            (
                1,
                ContainerSpec {
                    root: ContainerRoot::Param { base: base_bad, len: len_bad },
                    layout: bad_layout,
                    prefer_full_soa: false,
                },
            ),
        ];
        let stats = transmute_module(&mut fns, &specs, None);
        assert_eq!(stats.candidates_checked, 2);
        assert_eq!(stats.certified_hot_cold, 1);
        assert_eq!(stats.certified_full_soa, 0);
        assert_eq!(stats.rejected, 1);
        assert_eq!(stats.accesses_rewritten, 3);
        assert_eq!(stats.rollbacks, 0);
    }

    #[test]
    fn pos_heap_alloc_container_rewrites_alloc_size_and_fields() {
        let mut f = SsaFn::new(30, "heap_alloc_split_128b".to_string());
        let bb_entry = f.new_block();
        let bb_hdr = f.new_block();
        let bb_body = f.new_block();
        let bb_exit = f.new_block();

        let p_len = f.new_val(Ty::I64);
        let c_zero = f.new_val(Ty::I64);
        let c_one = f.new_val(Ty::I64);
        let orig_bytes = f.new_val(Ty::I64);
        let base_ptr = f.new_val(Ty::Ptr);
        f.params.push((AbiReg::Gpr(0), Ty::I64, p_len));

        let b0 = &mut f.blocks[bb_entry.index()];
        b0.insts.push(Inst::Param { dst: p_len, ty: Ty::I64, reg: AbiReg::Gpr(0) });
        b0.insts.push(Inst::Const { dst: c_zero, ty: Ty::I64, val: 0 });
        b0.insts.push(Inst::Const { dst: c_one, ty: Ty::I64, val: 1 });
        b0.insts.push(Inst::IntBinImm {
            dst: orig_bytes,
            ty: Ty::I64,
            op: IntBinOp::Shl,
            lhs: p_len,
            imm: 7,
        });
        let alloc_inst = b0.insts.len();
        b0.insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(1),
            args: vec![(AbiReg::Gpr(0), Ty::I64, orig_bytes)],
            rets: vec![(AbiReg::Gpr(0), Ty::Ptr, base_ptr)],
            lpad: None,
            lpad_catch: false,
        })));
        b0.term = Terminator::Jump(bb_hdr);

        let i_phi = f.new_val(Ty::I64);
        let acc_phi = f.new_val(Ty::I64);
        let i_next = f.new_val(Ty::I64);
        let acc_next = f.new_val(Ty::I64);

        let bh = &mut f.blocks[bb_hdr.index()];
        bh.phis.push(Phi {
            dst: i_phi,
            ty: Ty::I64,
            args: vec![(bb_entry, c_zero), (bb_body, i_next)],
        });
        bh.phis.push(Phi {
            dst: acc_phi,
            ty: Ty::I64,
            args: vec![(bb_entry, c_zero), (bb_body, acc_next)],
        });
        bh.term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: i_phi,
            rhs: p_len,
            then_bb: bb_body,
            else_bb: bb_exit,
        };

        let off_v = f.new_val(Ty::I64);
        let elem_p = f.new_val(Ty::Ptr);
        let k_v = f.new_val(Ty::I64);
        let bb = &mut f.blocks[bb_body.index()];
        bb.insts.push(Inst::IntBinImm {
            dst: off_v,
            ty: Ty::I64,
            op: IntBinOp::Shl,
            lhs: i_phi,
            imm: 7,
        });
        bb.insts.push(Inst::IntBin {
            dst: elem_p,
            ty: Ty::Ptr,
            op: IntBinOp::Add,
            lhs: base_ptr,
            rhs: off_v,
        });
        bb.insts.push(Inst::Store { ty: Ty::I64, ptr: elem_p, off: 0, val: i_phi });
        bb.insts.push(Inst::Load { dst: k_v, ty: Ty::I64, ptr: elem_p, off: 0 });
        bb.insts.push(Inst::IntBin {
            dst: acc_next,
            ty: Ty::I64,
            op: IntBinOp::Add,
            lhs: acc_phi,
            rhs: k_v,
        });
        bb.insts.push(Inst::IntBin {
            dst: i_next,
            ty: Ty::I64,
            op: IntBinOp::Add,
            lhs: i_phi,
            rhs: c_one,
        });
        bb.term = Terminator::Jump(bb_hdr);

        // Cold epilogue: free `base_ptr` via proven `no_capture` deallocator (Direct(2)).
        let be = &mut f.blocks[bb_exit.index()];
        be.insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(2),
            args: vec![(AbiReg::Gpr(0), Ty::Ptr, base_ptr)],
            rets: vec![],
            lpad: None,
            lpad_catch: false,
        })));
        be.term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc_phi)]);
        f.verify().unwrap();

        let attrs = vec![
            FnAttrs::default(),
            FnAttrs::default(),
            FnAttrs { no_capture: 1u16 << 0, ..FnAttrs::default() },
        ];
        let spec = ContainerSpec {
            root: ContainerRoot::HeapAlloc {
                alloc_block: bb_entry,
                alloc_inst,
                base: base_ptr,
                len: p_len,
            },
            layout: layout_128b_2hot_14cold(),
            prefer_full_soa: false,
        };
        let cert = transmute_fn(&mut f, &spec, Some(&attrs)).expect("HeapAlloc split");
        assert_eq!(cert.plan.mode, TransmuteMode::HotColdSplit);
        assert_eq!(cert.plan.planes[0].stride, 8);
        assert_eq!(cert.plan.planes[1].stride, 120);
        assert_eq!(cert.verified_accesses, 2);
        f.verify().expect("rewritten HeapAlloc SSA must verify");
    }

    // ========================================================================
    // Live Apple Silicon ARM64 MAP_JIT Bit-Exact Parity & Hardware Benchmark!
    // ========================================================================

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn jit_m5_aos_vs_hot_cold_split_and_full_soa_bit_exact_speedup() {
        use std::time::Instant;

        // 262,144 elements × 128 B = 32 MiB AoS (exceeds L2 cache, memory-bandwidth bound!)
        // HotColdSplit hot plane = 262,144 × 16 B = 4 MiB (8× smaller -> fits in L2!)
        // FullSoA hot plane      = 262,144 ×  8 B = 2 MiB (16× smaller -> fits in L2!)
        let n: usize = 262_144;
        let layout = layout_128b_2hot_14cold();

        // Populate deterministic 32 MiB AoS dataset.
        let mut aos_buf = vec![0u8; n * 128];
        for i in 0..n {
            let base_off = i * 128;
            let key = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(17);
            let weight = (i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9).wrapping_add(3);
            let cold0 = (i as u64).wrapping_mul(131).wrapping_add(0xCAFE_BABE);
            aos_buf[base_off..base_off + 8].copy_from_slice(&key.to_le_bytes());
            aos_buf[base_off + 8..base_off + 16].copy_from_slice(&weight.to_le_bytes());
            aos_buf[base_off + 16..base_off + 24].copy_from_slice(&cold0.to_le_bytes());
        }

        // --- Benchmark 1: Indexed 128B AoS vs HotColdSplit (16B hot plane + cold epilogue) ---
        let (mut f_aos_hc, base_hc, len_hc) = build_indexed_128b_scan_fn(true);
        let mut f_split_hc = f_aos_hc.clone();
        let spec_hc = ContainerSpec {
            root: ContainerRoot::Param { base: base_hc, len: len_hc },
            layout: layout.clone(),
            prefer_full_soa: false,
        };
        let cert_hc = transmute_fn(&mut f_split_hc, &spec_hc, None).expect("HotColdSplit");
        let split_buf = cert_hc.plan.pack_aos(&layout, &aos_buf, n);

        // --- Benchmark 2: Pointer-IV 128B AoS vs FullSoA (8B unit-stride hot plane) ---
        let (mut f_aos_soa, base_soa, len_soa) = build_ptr_iv_scan_fn(128);
        let mut f_soa = f_aos_soa.clone();
        let spec_soa = ContainerSpec {
            root: ContainerRoot::Param { base: base_soa, len: len_soa },
            layout: layout.clone(),
            prefer_full_soa: true,
        };
        let cert_soa = transmute_fn(&mut f_soa, &spec_soa, None).expect("FullSoA");
        let soa_buf = cert_soa.plan.pack_aos(&layout, &aos_buf, n);

        // Run standard scalar GVN on all four functions, then compile straight to native ARM64!
        crate::gvn::run(&mut f_aos_hc, 3);
        crate::gvn::run(&mut f_split_hc, 3);
        crate::gvn::run(&mut f_aos_soa, 3);
        crate::gvn::run(&mut f_soa, 3);

        let nf_aos_hc = crate::emit_a64::compile_fn(&f_aos_hc).expect("compile aos_hc");
        let nf_split_hc = crate::emit_a64::compile_fn(&f_split_hc).expect("compile split_hc");
        let nf_aos_soa = crate::emit_a64::compile_fn(&f_aos_soa).expect("compile aos_soa");
        let nf_soa = crate::emit_a64::compile_fn(&f_soa).expect("compile soa");

        let jit = jit_load_natives(vec![
            ("_w131_aos_hc", nf_aos_hc),
            ("_w131_split_hc", nf_split_hc),
            ("_w131_aos_soa", nf_aos_soa),
            ("_w131_soa", nf_soa),
        ]);

        use concorde_codegen::patch::sym_hash;
        type ScanFn = unsafe extern "C" fn(*const u8, u64) -> u64;
        let fn_aos_hc: ScanFn =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w131_aos_hc")).unwrap() as usize) };
        let fn_split_hc: ScanFn = unsafe {
            std::mem::transmute(jit.fn_addr(sym_hash("_w131_split_hc")).unwrap() as usize)
        };
        let fn_aos_soa: ScanFn = unsafe {
            std::mem::transmute(jit.fn_addr(sym_hash("_w131_aos_soa")).unwrap() as usize)
        };
        let fn_soa: ScanFn =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w131_soa")).unwrap() as usize) };

        // 1. Verify 100% bit-exact output parity on ALL 262,144 elements!
        let r_aos_hc = unsafe { fn_aos_hc(aos_buf.as_ptr(), n as u64) };
        let r_split_hc = unsafe { fn_split_hc(split_buf.as_ptr(), n as u64) };
        assert_eq!(
            r_aos_hc, r_split_hc,
            "HotColdSplit MUST match AoS bit-for-bit! aos={r_aos_hc:#x} split={r_split_hc:#x}"
        );

        let r_aos_soa = unsafe { fn_aos_soa(aos_buf.as_ptr(), n as u64) };
        let r_soa = unsafe { fn_soa(soa_buf.as_ptr(), n as u64) };
        assert_eq!(
            r_aos_soa, r_soa,
            "FullSoA MUST match AoS bit-for-bit! aos={r_aos_soa:#x} soa={r_soa:#x}"
        );

        // 2. Measure real Apple M5 hardware runtime over 40 timed passes (after warmup).
        let iters = 40u32;
        let mut sink = 0u64;

        let t0 = Instant::now();
        for _ in 0..iters {
            sink ^= unsafe { fn_aos_hc(aos_buf.as_ptr(), n as u64) };
        }
        let d_aos_hc = t0.elapsed();

        let t1 = Instant::now();
        for _ in 0..iters {
            sink ^= unsafe { fn_split_hc(split_buf.as_ptr(), n as u64) };
        }
        let d_split_hc = t1.elapsed();

        let t2 = Instant::now();
        for _ in 0..iters {
            sink ^= unsafe { fn_aos_soa(aos_buf.as_ptr(), n as u64) };
        }
        let d_aos_soa = t2.elapsed();

        let t3 = Instant::now();
        for _ in 0..iters {
            sink ^= unsafe { fn_soa(soa_buf.as_ptr(), n as u64) };
        }
        let d_soa = t3.elapsed();

        std::hint::black_box(sink);

        let speedup_hc = d_aos_hc.as_secs_f64() / d_split_hc.as_secs_f64().max(1e-9);
        let speedup_soa = d_aos_soa.as_secs_f64() / d_soa.as_secs_f64().max(1e-9);

        eprintln!(
            "[W131 I-04b M5 MAP_JIT] N={n} (32 MiB AoS) x {iters} iters:\n  \
             HotColdSplit (128B->16B): AoS={:.2}ms vs Split={:.2}ms => {:.2}x speedup (bit-exact {:#x})\n  \
             FullSoA      (128B->8B) : AoS={:.2}ms vs SoA  ={:.2}ms => {:.2}x speedup (bit-exact {:#x})",
            d_aos_hc.as_secs_f64() * 1e3,
            d_split_hc.as_secs_f64() * 1e3,
            speedup_hc,
            r_split_hc,
            d_aos_soa.as_secs_f64() * 1e3,
            d_soa.as_secs_f64() * 1e3,
            speedup_soa,
            r_soa,
        );

        assert!(
            speedup_hc >= 1.5,
            "expected >= 1.5x M5 hardware speedup for 128B->16B HotColdSplit, got {speedup_hc:.2}x"
        );
        assert!(
            speedup_soa >= 1.5,
            "expected >= 1.5x M5 hardware speedup for 128B->8B FullSoA, got {speedup_soa:.2}x"
        );
    }

    /// Builds a realistic 7-function module mirroring `/tmp/concorde2_bench` `aos_soa.rs` after
    /// Stage 2 inlining (`main` + `scan_hot` + `sum_cold_one` + `drop_glue` + `grow_one` + alloc/dealloc).
    fn build_aos_soa_full_module(
        loop_bound: u64,
        extra_caller_of_scan: bool,
        export_scan: bool,
        overlapping_byte_load_in_cold: bool,
    ) -> (Vec<Option<SsaFn>>, ModuleBuf) {
        let cap: u64 = 524_288;
        let alloc_bytes: u64 = cap * 128;

        // fn 0: __rdl_alloc, fn 1: __rdl_dealloc (stubs)
        let mut f_alloc = SsaFn::new(0, "__RNvC7___rustc11___rdl_alloc".into());
        let ba0 = f_alloc.new_block();
        let a_p0 = f_alloc.new_val(Ty::I64);
        let a_p1 = f_alloc.new_val(Ty::I64);
        let a_z = f_alloc.new_val(Ty::Ptr);
        f_alloc.params = vec![(AbiReg::Gpr(0), Ty::I64, a_p0), (AbiReg::Gpr(1), Ty::I64, a_p1)];
        f_alloc.blocks[ba0.index()].insts = vec![
            Inst::Param { dst: a_p0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: a_p1, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: a_z, ty: Ty::Ptr, val: 0 },
        ];
        f_alloc.blocks[ba0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, a_z)]);

        let mut f_dealloc = SsaFn::new(1, "__RNvC7___rustc13___rdl_dealloc".into());
        let bd0 = f_dealloc.new_block();
        f_dealloc.blocks[bd0.index()].term = Terminator::Ret(vec![]);

        // fn 5: trivial drop_glue<Vec<Entity>>
        let mut f_drop = SsaFn::new(5, "__RINvNtC4core3ptr9drop_glueINtNtC5alloc3vec3VecEE".into());
        let bdr0 = f_drop.new_block();
        let dr_p0 = f_drop.new_val(Ty::Ptr);
        let dr_cap = f_drop.new_val(Ty::I64);
        let dr_sz = f_drop.new_val(Ty::I64);
        let dr_ptr = f_drop.new_val(Ty::Ptr);
        let dr_al = f_drop.new_val(Ty::I64);
        f_drop.params = vec![(AbiReg::Gpr(0), Ty::Ptr, dr_p0)];
        f_drop.blocks[bdr0.index()].insts = vec![
            Inst::Param { dst: dr_p0, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Load { dst: dr_cap, ty: Ty::I64, ptr: dr_p0, off: 0 },
            Inst::IntBinImm { dst: dr_sz, ty: Ty::I64, op: IntBinOp::Shl, lhs: dr_cap, imm: 7 },
            Inst::Load { dst: dr_ptr, ty: Ty::Ptr, ptr: dr_p0, off: 8 },
            Inst::Const { dst: dr_al, ty: Ty::I64, val: 8 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, dr_ptr),
                    (AbiReg::Gpr(1), Ty::I64, dr_sz),
                    (AbiReg::Gpr(2), Ty::I64, dr_al),
                ],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_drop.blocks[bdr0.index()].term = Terminator::Ret(vec![]);

        // fn 6: grow_one (stub)
        let mut f_grow = SsaFn::new(6, "__RNvMNtC5alloc7raw_vec6RawVec8grow_one".into());
        let bg0 = f_grow.new_block();
        f_grow.blocks[bg0.index()].term = Terminator::Ret(vec![]);

        // fn 3: scan_hot(ptr: I64, len: I64, thresh: I64) -> (I64, I64)
        let mut f_scan = SsaFn::new(3, "__RNvC7aos_soa8scan_hot".into());
        f_scan.is_exported = export_scan;
        let bs0 = f_scan.new_block();
        let bs1 = f_scan.new_block();
        let bs2 = f_scan.new_block();
        let bs3 = f_scan.new_block();
        let bs4 = f_scan.new_block();
        let s_p0 = f_scan.new_val(Ty::I64);
        let s_ptr = f_scan.new_val(Ty::Ptr);
        let s_len = f_scan.new_val(Ty::I64);
        let s_thr = f_scan.new_val(Ty::I64);
        let s_z0 = f_scan.new_val(Ty::I64);
        let s_fz = f_scan.new_val(Ty::F64);
        let s_bytes = f_scan.new_val(Ty::I64);
        let s_end = f_scan.new_val(Ty::Ptr);
        f_scan.params = vec![
            (AbiReg::Gpr(0), Ty::I64, s_p0),
            (AbiReg::Gpr(1), Ty::I64, s_len),
            (AbiReg::Gpr(2), Ty::I64, s_thr),
        ];
        f_scan.blocks[bs0.index()].insts = vec![
            Inst::Param { dst: s_p0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Bitcast { dst: s_ptr, dst_ty: Ty::Ptr, src: s_p0 },
            Inst::Param { dst: s_len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: s_thr, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: s_z0, ty: Ty::I64, val: 0 },
            Inst::Const { dst: s_fz, ty: Ty::F64, val: 0 },
            Inst::IntBinImm { dst: s_bytes, ty: Ty::I64, op: IntBinOp::Shl, lhs: s_len, imm: 7 },
            Inst::IntBin { dst: s_end, ty: Ty::Ptr, op: IntBinOp::Add, lhs: s_ptr, rhs: s_bytes },
        ];
        f_scan.blocks[bs0.index()].term = Terminator::Jump(bs1);
        let s_hits = f_scan.new_val(Ty::I64);
        let s_acc = f_scan.new_val(Ty::F64);
        let s_cur = f_scan.new_val(Ty::Ptr);
        let s_next_cur = f_scan.new_val(Ty::Ptr);
        let s_next_hits = f_scan.new_val(Ty::I64);
        let s_next_acc = f_scan.new_val(Ty::F64);
        let s_ci = f_scan.new_val(Ty::I64);
        let s_ei = f_scan.new_val(Ty::I64);
        f_scan.blocks[bs1.index()].phis = vec![
            Phi { dst: s_hits, ty: Ty::I64, args: vec![(bs0, s_z0), (bs2, s_hits), (bs3, s_next_hits)] },
            Phi { dst: s_acc, ty: Ty::F64, args: vec![(bs0, s_fz), (bs2, s_acc), (bs3, s_next_acc)] },
            Phi { dst: s_cur, ty: Ty::Ptr, args: vec![(bs0, s_ptr), (bs2, s_next_cur), (bs3, s_next_cur)] },
        ];
        f_scan.blocks[bs1.index()].insts = vec![
            Inst::Bitcast { dst: s_ci, dst_ty: Ty::I64, src: s_cur },
            Inst::Bitcast { dst: s_ei, dst_ty: Ty::I64, src: s_end },
        ];
        f_scan.blocks[bs1.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: s_ci,
            rhs: s_ei,
            then_bb: bs4,
            else_bb: bs2,
        };
        let s_key = f_scan.new_val(Ty::I64);
        f_scan.blocks[bs2.index()].insts = vec![
            Inst::IntBinImm { dst: s_next_cur, ty: Ty::Ptr, op: IntBinOp::Add, lhs: s_cur, imm: 128 },
            Inst::Load { dst: s_key, ty: Ty::I64, ptr: s_cur, off: 0 },
        ];
        f_scan.blocks[bs2.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: s_key,
            rhs: s_thr,
            then_bb: bs1,
            else_bb: bs3,
        };
        let s_sc = f_scan.new_val(Ty::F64);
        f_scan.blocks[bs3.index()].insts = vec![
            Inst::IntBinImm { dst: s_next_hits, ty: Ty::I64, op: IntBinOp::Add, lhs: s_hits, imm: 1 },
            Inst::Load { dst: s_sc, ty: Ty::F64, ptr: s_cur, off: 8 },
            Inst::FltBin { dst: s_next_acc, ty: Ty::F64, op: crate::ir::FltBinOp::FAdd, lhs: s_acc, rhs: s_sc },
        ];
        f_scan.blocks[bs3.index()].term = Terminator::Jump(bs1);
        let s_ret_f = f_scan.new_val(Ty::I64);
        f_scan.blocks[bs4.index()].insts =
            vec![Inst::Bitcast { dst: s_ret_f, dst_ty: Ty::I64, src: s_acc }];
        f_scan.blocks[bs4.index()].term =
            Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s_hits), (AbiReg::Gpr(1), Ty::I64, s_ret_f)]);

        // fn 4: sum_cold_one(ptr: I64, len: I64, idx: I64) -> I64 (IPSCCP-folded const elem 0x40000!)
        let mut f_cold = SsaFn::new(4, "__RNvC7aos_soa12sum_cold_one".into());
        let bc0 = f_cold.new_block();
        let c_p0 = f_cold.new_val(Ty::I64);
        let c_ptr = f_cold.new_val(Ty::Ptr);
        let c_len = f_cold.new_val(Ty::I64);
        let c_idx = f_cold.new_val(Ty::I64);
        let c_off = f_cold.new_val(Ty::I64);
        let c_elem = f_cold.new_val(Ty::Ptr);
        let c_v0 = f_cold.new_val(Ty::I64);
        let c_v1 = f_cold.new_val(Ty::I64);
        let c_sum = f_cold.new_val(Ty::I64);
        f_cold.params = vec![
            (AbiReg::Gpr(0), Ty::I64, c_p0),
            (AbiReg::Gpr(1), Ty::I64, c_len),
            (AbiReg::Gpr(2), Ty::I64, c_idx),
        ];
        let mut cold_insts = vec![
            Inst::Param { dst: c_p0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Bitcast { dst: c_ptr, dst_ty: Ty::Ptr, src: c_p0 },
            Inst::Param { dst: c_len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: c_idx, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: c_off, ty: Ty::I64, val: 0x200_0000 }, // 262144 * 128
            Inst::IntBin { dst: c_elem, ty: Ty::Ptr, op: IntBinOp::Add, lhs: c_ptr, rhs: c_off },
            Inst::Load { dst: c_v0, ty: Ty::I64, ptr: c_elem, off: 16 },
            Inst::Load { dst: c_v1, ty: Ty::I64, ptr: c_elem, off: 120 },
            Inst::IntBin { dst: c_sum, ty: Ty::I64, op: IntBinOp::Add, lhs: c_v0, rhs: c_v1 },
        ];
        if overlapping_byte_load_in_cold {
            let bad_b = f_cold.new_val(Ty::I8);
            cold_insts.push(Inst::Load { dst: bad_b, ty: Ty::I8, ptr: c_ptr, off: 0 });
        }
        f_cold.blocks[bc0.index()].insts = cold_insts;
        f_cold.blocks[bc0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c_sum)]);

        // fn 2: main
        let mut f_main = SsaFn::new(2, "__RNvC7aos_soa4main".into());
        let s_vec = f_main.new_slot(24, 8, 0);
        let s_cold_buf = f_main.new_slot(112, 8, 24);
        let s_bb = f_main.new_slot(24, 8, 136);
        let bm_entry = f_main.new_block();
        let bm_hdr = f_main.new_block();
        let bm_body = f_main.new_block();
        let bm_grow = f_main.new_block();
        let bm_push = f_main.new_block();
        let bm_after = f_main.new_block();
        let bm_hot_hdr = f_main.new_block();
        let bm_hot_body = f_main.new_block();
        let bm_exit = f_main.new_block();
        let bm_lpad = f_main.new_block();

        let m_cap = f_main.new_val(Ty::I64);
        let m_bytes = f_main.new_val(Ty::I64);
        let m_align = f_main.new_val(Ty::I64);
        let m_zero = f_main.new_val(Ty::I64);
        let m_ptr = f_main.new_val(Ty::Ptr);
        f_main.blocks[bm_entry.index()].insts = vec![
            Inst::Const { dst: m_cap, ty: Ty::I64, val: cap },
            Inst::Const { dst: m_bytes, ty: Ty::I64, val: alloc_bytes },
            Inst::Const { dst: m_align, ty: Ty::I64, val: 8 },
            Inst::Const { dst: m_zero, ty: Ty::I64, val: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![(AbiReg::Gpr(0), Ty::I64, m_bytes), (AbiReg::Gpr(1), Ty::I64, m_align)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, m_ptr)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::SlotStore { ty: Ty::Ptr, slot: s_vec, off: 8, val: m_ptr },
            Inst::SlotStore { ty: Ty::I64, slot: s_vec, off: 0, val: m_cap },
            Inst::SlotStore { ty: Ty::I64, slot: s_vec, off: 16, val: m_zero },
        ];
        f_main.blocks[bm_entry.index()].term = Terminator::Jump(bm_hdr);

        let m_iv = f_main.new_val(Ty::I64);
        let m_iv_next = f_main.new_val(Ty::I64);
        f_main.blocks[bm_hdr.index()].phis = vec![Phi {
            dst: m_iv,
            ty: Ty::I64,
            args: vec![(bm_entry, m_zero), (bm_push, m_iv_next)],
        }];
        f_main.blocks[bm_hdr.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: m_iv,
            imm: loop_bound,
            then_bb: bm_body,
            else_bb: bm_after,
        };

        let m_cold_src = f_main.new_val(Ty::Ptr);
        let m_s_addr = f_main.new_val(Ty::Ptr);
        let m_len_cur = f_main.new_val(Ty::I64);
        let m_cap_cur = f_main.new_val(Ty::I64);
        let m_fval = f_main.new_val(Ty::F64);
        f_main.blocks[bm_body.index()].insts = vec![
            Inst::StackAddr { dst: m_cold_src, slot: s_cold_buf, off: 0 },
            Inst::StackAddr { dst: m_s_addr, slot: s_vec, off: 0 },
            Inst::IntToFlt { dst: m_fval, dst_ty: Ty::F64, src_ty: Ty::I64, signed: false, src: m_iv },
            Inst::SlotLoad { dst: m_len_cur, ty: Ty::I64, slot: s_vec, off: 16 },
            Inst::SlotLoad { dst: m_cap_cur, ty: Ty::I64, slot: s_vec, off: 0 },
        ];
        f_main.blocks[bm_body.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::Ne,
            lhs: m_len_cur,
            rhs: m_cap_cur,
            then_bb: bm_push,
            else_bb: bm_grow,
        };

        let m_sa_i64 = f_main.new_val(Ty::I64);
        f_main.blocks[bm_grow.index()].is_cold = true;
        f_main.blocks[bm_grow.index()].insts = vec![
            Inst::Bitcast { dst: m_sa_i64, dst_ty: Ty::I64, src: m_s_addr },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(6),
                args: vec![(AbiReg::Gpr(0), Ty::I64, m_sa_i64)],
                rets: vec![],
                lpad: Some(bm_lpad),
                lpad_catch: false,
            })),
        ];
        f_main.blocks[bm_grow.index()].term = Terminator::Jump(bm_push);

        let m_p_push = f_main.new_val(Ty::Ptr);
        let m_off_push = f_main.new_val(Ty::I64);
        let m_elem = f_main.new_val(Ty::Ptr);
        let m_cold_dst = f_main.new_val(Ty::Ptr);
        let m_len_next = f_main.new_val(Ty::I64);
        f_main.blocks[bm_push.index()].insts = vec![
            Inst::SlotLoad { dst: m_p_push, ty: Ty::Ptr, slot: s_vec, off: 8 },
            Inst::IntBinImm { dst: m_off_push, ty: Ty::I64, op: IntBinOp::Shl, lhs: m_len_cur, imm: 7 },
            Inst::IntBin { dst: m_elem, ty: Ty::Ptr, op: IntBinOp::Add, lhs: m_p_push, rhs: m_off_push },
            Inst::Store { ty: Ty::I64, ptr: m_elem, off: 0, val: m_iv },
            Inst::Store { ty: Ty::F64, ptr: m_elem, off: 8, val: m_fval },
            Inst::IntBinImm { dst: m_cold_dst, ty: Ty::Ptr, op: IntBinOp::Add, lhs: m_elem, imm: 16 },
            Inst::MemCpy { dst: m_cold_dst, src: m_cold_src, len: 112 },
            Inst::IntBinImm { dst: m_len_next, ty: Ty::I64, op: IntBinOp::Add, lhs: m_len_cur, imm: 1 },
            Inst::SlotStore { ty: Ty::I64, slot: s_vec, off: 16, val: m_len_next },
            Inst::IntBinImm { dst: m_iv_next, ty: Ty::I64, op: IntBinOp::Add, lhs: m_iv, imm: 1 },
        ];
        f_main.blocks[bm_push.index()].term = Terminator::Jump(bm_hdr);

        // Cold call `sum_cold_one(ptr, len, 0x40000)` at depth 0!
        let m_cp = f_main.new_val(Ty::Ptr);
        let m_cl = f_main.new_val(Ty::I64);
        let m_ci = f_main.new_val(Ty::I64);
        let m_cp_i = f_main.new_val(Ty::I64);
        let m_cold_res = f_main.new_val(Ty::I64);
        f_main.blocks[bm_after.index()].insts = vec![
            Inst::SlotLoad { dst: m_cp, ty: Ty::Ptr, slot: s_vec, off: 8 },
            Inst::SlotLoad { dst: m_cl, ty: Ty::I64, slot: s_vec, off: 16 },
            Inst::Const { dst: m_ci, ty: Ty::I64, val: 0x40000 },
            Inst::Bitcast { dst: m_cp_i, dst_ty: Ty::I64, src: m_cp },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(4),
                args: vec![
                    (AbiReg::Gpr(0), Ty::I64, m_cp_i),
                    (AbiReg::Gpr(1), Ty::I64, m_cl),
                    (AbiReg::Gpr(2), Ty::I64, m_ci),
                ],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, m_cold_res)],
                lpad: Some(bm_lpad),
                lpad_catch: false,
            })),
        ];
        f_main.blocks[bm_after.index()].term = Terminator::Jump(bm_hot_hdr);

        // Hot outer loop (16 iters) calling `scan_hot(black_box(ptr), black_box(len), 32768)`!
        let m_it = f_main.new_val(Ty::I64);
        let m_it_next = f_main.new_val(Ty::I64);
        let m_acc = f_main.new_val(Ty::I64);
        let m_acc_next = f_main.new_val(Ty::I64);
        f_main.blocks[bm_hot_hdr.index()].phis = vec![
            Phi { dst: m_it, ty: Ty::I64, args: vec![(bm_after, m_zero), (bm_hot_body, m_it_next)] },
            Phi { dst: m_acc, ty: Ty::I64, args: vec![(bm_after, m_cold_res), (bm_hot_body, m_acc_next)] },
        ];
        f_main.blocks[bm_hot_hdr.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: m_it,
            imm: 16,
            then_bb: bm_hot_body,
            else_bb: bm_exit,
        };

        let m_hp = f_main.new_val(Ty::Ptr);
        let m_hl = f_main.new_val(Ty::I64);
        let m_bb_p_a = f_main.new_val(Ty::Ptr);
        let m_bb_p = f_main.new_val(Ty::I64);
        let m_bb_l_a = f_main.new_val(Ty::Ptr);
        let m_bb_l = f_main.new_val(Ty::I64);
        let m_thr = f_main.new_val(Ty::I64);
        let m_h_out = f_main.new_val(Ty::I64);
        let m_s_out = f_main.new_val(Ty::I64);
        f_main.blocks[bm_hot_body.index()].insts = vec![
            Inst::SlotLoad { dst: m_hp, ty: Ty::Ptr, slot: s_vec, off: 8 },
            Inst::SlotLoad { dst: m_hl, ty: Ty::I64, slot: s_vec, off: 16 },
            Inst::SlotStore { ty: Ty::Ptr, slot: s_bb, off: 8, val: m_hp },
            Inst::SlotStore { ty: Ty::I64, slot: s_bb, off: 16, val: m_hl },
            Inst::StackAddr { dst: m_bb_p_a, slot: s_bb, off: 8 },
            Inst::AtomicLoad { dst: m_bb_p, ty: Ty::I64, ord: crate::ir::AtomicOrd::Relaxed, ptr: m_bb_p_a },
            Inst::StackAddr { dst: m_bb_l_a, slot: s_bb, off: 16 },
            Inst::AtomicLoad { dst: m_bb_l, ty: Ty::I64, ord: crate::ir::AtomicOrd::Relaxed, ptr: m_bb_l_a },
            Inst::Const { dst: m_thr, ty: Ty::I64, val: 32768 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(3),
                args: vec![
                    (AbiReg::Gpr(0), Ty::I64, m_bb_p),
                    (AbiReg::Gpr(1), Ty::I64, m_bb_l),
                    (AbiReg::Gpr(2), Ty::I64, m_thr),
                ],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, m_h_out), (AbiReg::Gpr(1), Ty::I64, m_s_out)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: m_acc_next, ty: Ty::I64, op: IntBinOp::Add, lhs: m_acc, rhs: m_h_out },
            Inst::IntBinImm { dst: m_it_next, ty: Ty::I64, op: IntBinOp::Add, lhs: m_it, imm: 1 },
        ];
        f_main.blocks[bm_hot_body.index()].term = Terminator::Jump(bm_hot_hdr);

        let m_dp = f_main.new_val(Ty::Ptr);
        let m_dc = f_main.new_val(Ty::I64);
        let m_ds = f_main.new_val(Ty::I64);
        f_main.blocks[bm_exit.index()].insts = vec![
            Inst::SlotLoad { dst: m_dc, ty: Ty::I64, slot: s_vec, off: 0 },
            Inst::IntBinImm { dst: m_ds, ty: Ty::I64, op: IntBinOp::Shl, lhs: m_dc, imm: 7 },
            Inst::SlotLoad { dst: m_dp, ty: Ty::Ptr, slot: s_vec, off: 8 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, m_dp),
                    (AbiReg::Gpr(1), Ty::I64, m_ds),
                    (AbiReg::Gpr(2), Ty::I64, m_align),
                ],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_main.blocks[bm_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, m_acc)]);

        let m_lp_ex = f_main.new_val(Ty::Ptr);
        let m_lp_sa = f_main.new_val(Ty::Ptr);
        f_main.blocks[bm_lpad.index()].is_cold = true;
        f_main.blocks[bm_lpad.index()].insts = vec![
            Inst::Param { dst: m_lp_ex, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::StackAddr { dst: m_lp_sa, slot: s_vec, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(5),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, m_lp_sa)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_main.blocks[bm_lpad.index()].term = Terminator::Trap;

        let mut fns = vec![
            Some(f_alloc),
            Some(f_dealloc),
            Some(f_main),
            Some(f_scan),
            Some(f_cold),
            Some(f_drop),
            Some(f_grow),
        ];

        if extra_caller_of_scan {
            let mut f_extra = SsaFn::new(7, "__RNvC7aos_soa12other_caller".into());
            let be0 = f_extra.new_block();
            let ep = f_extra.new_val(Ty::I64);
            let el = f_extra.new_val(Ty::I64);
            let et = f_extra.new_val(Ty::I64);
            let r0 = f_extra.new_val(Ty::I64);
            let r1 = f_extra.new_val(Ty::I64);
            f_extra.params = vec![
                (AbiReg::Gpr(0), Ty::I64, ep),
                (AbiReg::Gpr(1), Ty::I64, el),
                (AbiReg::Gpr(2), Ty::I64, et),
            ];
            f_extra.blocks[be0.index()].insts = vec![
                Inst::Param { dst: ep, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: el, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: et, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(3),
                    args: vec![
                        (AbiReg::Gpr(0), Ty::I64, ep),
                        (AbiReg::Gpr(1), Ty::I64, el),
                        (AbiReg::Gpr(2), Ty::I64, et),
                    ],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, r0), (AbiReg::Gpr(1), Ty::I64, r1)],
                    lpad: None,
                    lpad_catch: false,
                })),
            ];
            f_extra.blocks[be0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r0)]);
            fns.push(Some(f_extra));
        }

        for f in fns.iter().flatten() {
            f.verify().expect("valid initial module fn");
        }

        let ctx = concorde_gpu::MetalContext::host_only();
        let n = fns.len();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 8, funcs: n, blocks: n }).unwrap();
        m.n_funcs = n;
        for f in fns.iter().flatten() {
            m.names.push(f.name.clone().into_boxed_str());
        }
        (fns, m)
    }

    #[test]
    fn wave132_run_module_aos_soa_vec_with_black_box_memcpy_drop_glue_and_dead_grow() {
        let (mut fns, m) = build_aos_soa_full_module(524_288, false, false, false);
        let stats = run_module(&mut fns, &m, 3, None);
        assert_eq!(stats.certified_hot_cold, 1, "must automatically split closed-world Vec<Entity>!");
        assert_eq!(stats.accesses_rewritten, 7, "3 in main + 2 in scan_hot + 2 in sum_cold_one!");
        assert_eq!(stats.rollbacks, 0);

        for f in fns.iter().flatten() {
            f.verify().expect("every transformed module function must verify cleanly");
        }

        // Verify `scan_hot` pointer-IV step shrunk 128B -> 16B!
        let f_scan = fns[3].as_ref().unwrap();
        let has_step_16 = f_scan.blocks.iter().any(|b| {
            b.insts.iter().any(|i| {
                matches!(*i, Inst::IntBinImm { ty: Ty::Ptr, op: IntBinOp::Add, imm: 16, .. })
            })
        });
        assert!(has_step_16, "scan_hot pointer-IV stride MUST shrink 128B -> 16B!");

        // Verify `sum_cold_one` offsets remapped from (16, 120) -> (0, 104)!
        let f_cold = fns[4].as_ref().unwrap();
        let cold_offs: Vec<i32> = f_cold.blocks[0]
            .insts
            .iter()
            .filter_map(|i| match *i {
                Inst::Load { off, .. } => Some(off),
                _ => None,
            })
            .collect();
        assert_eq!(cold_offs, vec![0, 104], "sum_cold_one cold offsets must remap 16->0, 120->104!");
    }

    #[test]
    fn wave132_run_module_hostile_rejects_reachable_grow_second_caller_export_and_raw_byte_load() {
        // A. Reachable grow_one (`loop_bound = 524_289 > cap = 524_288`) -> MUST REJECT!
        let (mut fns_a, m_a) = build_aos_soa_full_module(524_289, false, false, false);
        assert_eq!(run_module(&mut fns_a, &m_a, 3, None).certified_hot_cold, 0);

        // B. Second unrelated caller of `scan_hot` -> MUST REJECT!
        let (mut fns_b, m_b) = build_aos_soa_full_module(524_288, true, false, false);
        assert_eq!(run_module(&mut fns_b, &m_b, 3, None).certified_hot_cold, 0);

        // C. Exported `scan_hot` -> MUST REJECT!
        let (mut fns_c, m_c) = build_aos_soa_full_module(524_288, false, true, false);
        assert_eq!(run_module(&mut fns_c, &m_c, 3, None).certified_hot_cold, 0);

        // D. Overlapping raw byte load (`Load(I8, ptr, 0)` like `hash_raw_bytes`) -> MUST REJECT!
        let (mut fns_d, m_d) = build_aos_soa_full_module(524_288, false, false, true);
        assert_eq!(run_module(&mut fns_d, &m_d, 3, None).certified_hot_cold, 0);
    }

    /// Helper: builds a minimal `Box<[T]>` (16-byte slot + `__rdl_alloc_zeroed(cap * 64, 8)`)
    /// module with init loop, hot `PtrIv` callee, cold check, and trivial `drop_glue`.
    fn build_box_slice_module(cap: u64, escape_ffi: bool) -> (Vec<Option<SsaFn>>, ModuleBuf) {
        let ctx = concorde_gpu::MetalContext::host_only();
        // fn 0: __rdl_alloc_zeroed, fn 1: __rdl_dealloc, fn 2: drop_box_slice,
        // fn 3: scan_hot, fn 4: external_ffi, fn 5: owner_main
        let mut f_alloc = SsaFn::new(0, "__rdl_alloc_zeroed".into());
        let ab = f_alloc.new_block();
        let ap = f_alloc.new_val(Ty::Ptr);
        f_alloc.blocks[ab.index()].insts = vec![Inst::Const { dst: ap, ty: Ty::Ptr, val: 0 }];
        f_alloc.blocks[ab.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, ap)]);

        let mut f_dealloc = SsaFn::new(1, "__rdl_dealloc".into());
        let db = f_dealloc.new_block();
        f_dealloc.blocks[db.index()].term = Terminator::Ret(vec![]);

        let mut f_drop = SsaFn::new(2, "drop_box_slice".into());
        let drb = f_drop.new_block();
        let dp0 = f_drop.new_val(Ty::Ptr);
        let dptr = f_drop.new_val(Ty::Ptr);
        let dlen = f_drop.new_val(Ty::I64);
        let dsz = f_drop.new_val(Ty::I64);
        let dal = f_drop.new_val(Ty::I64);
        f_drop.params = vec![(AbiReg::Gpr(0), Ty::Ptr, dp0)];
        f_drop.blocks[drb.index()].insts = vec![
            Inst::Param { dst: dp0, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Load { dst: dptr, ty: Ty::Ptr, ptr: dp0, off: 0 },
            Inst::Load { dst: dlen, ty: Ty::I64, ptr: dp0, off: 8 },
            Inst::IntBinImm { dst: dsz, ty: Ty::I64, op: IntBinOp::Shl, lhs: dlen, imm: 6 },
            Inst::Const { dst: dal, ty: Ty::I64, val: 8 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, dptr),
                    (AbiReg::Gpr(1), Ty::I64, dsz),
                    (AbiReg::Gpr(2), Ty::I64, dal),
                ],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_drop.blocks[drb.index()].term = Terminator::Ret(vec![]);

        // fn 3: scan_hot(ptr, len) -> sum of (key@0 + weight@8) across 64B elements
        let mut f_scan = SsaFn::new(3, "scan_hot_box".into());
        let sb0 = f_scan.new_block();
        let sb1 = f_scan.new_block();
        let sb2 = f_scan.new_block();
        f_scan.blocks[sb1.index()].loop_depth = 1;
        let sp = f_scan.new_val(Ty::Ptr);
        let slen = f_scan.new_val(Ty::I64);
        let sbytes = f_scan.new_val(Ty::I64);
        let send = f_scan.new_val(Ty::Ptr);
        let szero = f_scan.new_val(Ty::I64);
        let siv = f_scan.new_val(Ty::Ptr);
        let sacc = f_scan.new_val(Ty::I64);
        let sk = f_scan.new_val(Ty::I64);
        let sw = f_scan.new_val(Ty::I64);
        let skw = f_scan.new_val(Ty::I64);
        let sacc2 = f_scan.new_val(Ty::I64);
        let siv2 = f_scan.new_val(Ty::Ptr);
        f_scan.params = vec![(AbiReg::Gpr(0), Ty::Ptr, sp), (AbiReg::Gpr(1), Ty::I64, slen)];
        f_scan.blocks[sb0.index()].insts = vec![
            Inst::Param { dst: sp, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: slen, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::IntBinImm { dst: sbytes, ty: Ty::I64, op: IntBinOp::Shl, lhs: slen, imm: 6 },
            Inst::IntBin { dst: send, ty: Ty::Ptr, op: IntBinOp::Add, lhs: sp, rhs: sbytes },
            Inst::Const { dst: szero, ty: Ty::I64, val: 0 },
        ];
        f_scan.blocks[sb0.index()].term = Terminator::Jump(sb1);
        f_scan.blocks[sb1.index()].phis = vec![
            Phi { dst: siv, ty: Ty::Ptr, args: vec![(sb0, sp), (sb1, siv2)] },
            Phi { dst: sacc, ty: Ty::I64, args: vec![(sb0, szero), (sb1, sacc2)] },
        ];
        f_scan.blocks[sb1.index()].insts = vec![
            Inst::Load { dst: sk, ty: Ty::I64, ptr: siv, off: 0 },
            Inst::Load { dst: sw, ty: Ty::I64, ptr: siv, off: 8 },
            Inst::IntBin { dst: skw, ty: Ty::I64, op: IntBinOp::Add, lhs: sk, rhs: sw },
            Inst::IntBin { dst: sacc2, ty: Ty::I64, op: IntBinOp::Add, lhs: sacc, rhs: skw },
            Inst::IntBinImm { dst: siv2, ty: Ty::Ptr, op: IntBinOp::Add, lhs: siv, imm: 64 },
        ];
        f_scan.blocks[sb1.index()].term = Terminator::BrICmp {
            ty: Ty::Ptr,
            op: ICmpOp::Ne,
            lhs: siv2,
            rhs: send,
            then_bb: sb1,
            else_bb: sb2,
        };
        f_scan.blocks[sb2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sacc2)]);

        let mut f_ffi = SsaFn::new(4, "ext_from_raw_parts".into());
        let fb = f_ffi.new_block();
        f_ffi.blocks[fb.index()].term = Terminator::Ret(vec![]);

        // fn 5: owner_main
        let mut f_main = SsaFn::new(5, "owner_box_main".into());
        let box_slot = f_main.new_slot(16, 8, 0);
        let mb0 = f_main.new_block();
        let mb_init = f_main.new_block();
        let mb_done = f_main.new_block();
        f_main.blocks[mb_init.index()].loop_depth = 1;

        let c_sz = f_main.new_val(Ty::I64);
        let c_al = f_main.new_val(Ty::I64);
        let c_cap = f_main.new_val(Ty::I64);
        let c_zero = f_main.new_val(Ty::I64);
        let c_k = f_main.new_val(Ty::I64);
        let c_cold = f_main.new_val(Ty::I64);
        let ptr = f_main.new_val(Ty::Ptr);
        let iv = f_main.new_val(Ty::I64);
        let off = f_main.new_val(Ty::I64);
        let ep = f_main.new_val(Ty::Ptr);
        let iv_next = f_main.new_val(Ty::I64);
        let p_ld = f_main.new_val(Ty::Ptr);
        let l_ld = f_main.new_val(Ty::I64);
        let s_res = f_main.new_val(Ty::I64);
        let cold_ld = f_main.new_val(Ty::I64);
        let total = f_main.new_val(Ty::I64);
        let box_addr = f_main.new_val(Ty::Ptr);

        f_main.blocks[mb0.index()].insts = vec![
            Inst::Const { dst: c_sz, ty: Ty::I64, val: cap * 64 },
            Inst::Const { dst: c_al, ty: Ty::I64, val: 8 },
            Inst::Const { dst: c_cap, ty: Ty::I64, val: cap },
            Inst::Const { dst: c_zero, ty: Ty::I64, val: 0 },
            Inst::Const { dst: c_k, ty: Ty::I64, val: 7 },
            Inst::Const { dst: c_cold, ty: Ty::I64, val: 99 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![(AbiReg::Gpr(0), Ty::I64, c_sz), (AbiReg::Gpr(1), Ty::I64, c_al)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, ptr)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::SlotStore { ty: Ty::Ptr, slot: box_slot, off: 0, val: ptr },
            Inst::SlotStore { ty: Ty::I64, slot: box_slot, off: 8, val: c_cap },
        ];
        f_main.blocks[mb0.index()].term = Terminator::Jump(mb_init);

        f_main.blocks[mb_init.index()].phis = vec![
            Phi { dst: iv, ty: Ty::I64, args: vec![(mb0, c_zero), (mb_init, iv_next)] },
        ];
        f_main.blocks[mb_init.index()].insts = vec![
            Inst::IntBinImm { dst: off, ty: Ty::I64, op: IntBinOp::Shl, lhs: iv, imm: 6 },
            Inst::IntBin { dst: ep, ty: Ty::Ptr, op: IntBinOp::Add, lhs: ptr, rhs: off },
            Inst::Store { ty: Ty::I64, ptr: ep, off: 0, val: iv },
            Inst::Store { ty: Ty::I64, ptr: ep, off: 8, val: c_k },
            Inst::Store { ty: Ty::I64, ptr: ep, off: 16, val: c_cold },
            Inst::IntBinImm { dst: iv_next, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ];
        f_main.blocks[mb_init.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: iv_next,
            rhs: c_cap,
            then_bb: mb_init,
            else_bb: mb_done,
        };

        let mut done_insts = vec![
            Inst::SlotLoad { dst: p_ld, ty: Ty::Ptr, slot: box_slot, off: 0 },
            Inst::SlotLoad { dst: l_ld, ty: Ty::I64, slot: box_slot, off: 8 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(3),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_ld), (AbiReg::Gpr(1), Ty::I64, l_ld)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, s_res)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Load { dst: cold_ld, ty: Ty::I64, ptr: p_ld, off: 16 },
            Inst::IntBin { dst: total, ty: Ty::I64, op: IntBinOp::Add, lhs: s_res, rhs: cold_ld },
            Inst::StackAddr { dst: box_addr, slot: box_slot, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, box_addr)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        if escape_ffi {
            done_insts.push(Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(0),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_ld)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })));
        }
        f_main.blocks[mb_done.index()].insts = done_insts;
        f_main.blocks[mb_done.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, total)]);

        let fns = vec![
            Some(f_alloc),
            Some(f_dealloc),
            Some(f_drop),
            Some(f_scan),
            Some(f_ffi),
            Some(f_main),
        ];
        let n = fns.len();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 8, funcs: n, blocks: n }).unwrap();
        m.n_funcs = n;
        for f in fns.iter().flatten() {
            m.names.push(f.name.clone().into_boxed_str());
        }
        m.imports.push("external_from_raw_parts".into());
        (fns, m)
    }

    #[test]
    fn wave133_box_slice_zeroed_alloc_16b_slot_hot_cold_split_live_jit() {
        let cap = 128u64;
        let (mut fns, m) = build_box_slice_module(cap, false);
        let stats = run_module(&mut fns, &m, 3, None);
        assert_eq!(stats.certified_hot_cold, 1, "Box<[T]> 16B slot + alloc_zeroed must split!");
        assert_eq!(stats.accesses_rewritten, 6, "3 init stores + 2 hot scan loads + 1 cold load");
        for f in fns.iter().flatten() {
            f.verify().expect("transformed Box<[T]> module must verify cleanly");
        }
        // Verify scan_hot pointer-IV stride shrunk 64B -> 16B!
        let f_scan = fns[3].as_ref().unwrap();
        let has_step_16 = f_scan.blocks.iter().any(|b| {
            b.insts.iter().any(|i| {
                matches!(*i, Inst::IntBinImm { ty: Ty::Ptr, op: IntBinOp::Add, imm: 16, .. })
            })
        });
        assert!(has_step_16, "Box<[T]> hot scan IV stride must shrink 64B -> 16B!");

        // Execute the transformed `scan_hot` live on Apple Silicon MAP_JIT over a split buffer!
        #[cfg(target_arch = "aarch64")]
        {
            use concorde_codegen::patch::sym_hash;
            let nf = crate::emit_a64::compile_fn(f_scan).expect("compile split scan_hot_box");
            let mut jit = jit_load_natives(vec![("_w133_scan_hot_box", nf)]);
            let mut buf = vec![0u64; (cap as usize) * 8];
            for i in 0..cap as usize {
                buf[i * 2] = i as u64;
                buf[i * 2 + 1] = 7;
            }
            let got = jit
                .call_i64(sym_hash("_w133_scan_hot_box"), buf.as_ptr() as i64, cap as i64)
                .expect("call _w133_scan_hot_box") as u64;
            let expected: u64 = (0..cap).map(|i| i + 7).sum();
            assert_eq!(got, expected, "split Box<[T]> hot scan must match bit-exact on live ARM64 JIT!");
        }
    }

    #[test]
    fn wave133_intra_fn_single_fn_mut_update_and_direct_ssa_splat_split() {
        let ctx = concorde_gpu::MetalContext::host_only();
        let cap = 128u64;

        // Direct-SSA `malloc(cap * 64)` splat-array (0 stack slots, 0 callees!):
        // init loop writes (key@0, weight@8, cold@16), hot PtrIv read-modify-write loop updates
        // `key += weight`, and depth-0 cold read sums `cold@16` + final `key@0`!
        let mut f_alloc = SsaFn::new(0, "malloc".into());
        let ab = f_alloc.new_block();
        let ap = f_alloc.new_val(Ty::Ptr);
        f_alloc.blocks[ab.index()].insts = vec![Inst::Const { dst: ap, ty: Ty::Ptr, val: 0 }];
        f_alloc.blocks[ab.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, ap)]);

        let mut f_free = SsaFn::new(1, "free".into());
        let fb = f_free.new_block();
        f_free.blocks[fb.index()].term = Terminator::Ret(vec![]);

        let mut f_own = SsaFn::new(2, "single_fn_splat_update".into());
        let b0 = f_own.new_block();
        let b_init = f_own.new_block();
        let b_pre = f_own.new_block();
        let b_hot = f_own.new_block();
        let b_done = f_own.new_block();
        f_own.blocks[b_init.index()].loop_depth = 1;
        f_own.blocks[b_hot.index()].loop_depth = 2;

        let c_bytes = f_own.new_val(Ty::I64);
        let c_cap = f_own.new_val(Ty::I64);
        let c_zero = f_own.new_val(Ty::I64);
        let c_w = f_own.new_val(Ty::I64);
        let c_cold = f_own.new_val(Ty::I64);
        let ptr = f_own.new_val(Ty::Ptr);
        let iv = f_own.new_val(Ty::I64);
        let off = f_own.new_val(Ty::I64);
        let ep = f_own.new_val(Ty::Ptr);
        let iv2 = f_own.new_val(Ty::I64);
        let end_p = f_own.new_val(Ty::Ptr);
        let piv = f_own.new_val(Ty::Ptr);
        let acc = f_own.new_val(Ty::I64);
        let k_ld = f_own.new_val(Ty::I64);
        let w_ld = f_own.new_val(Ty::I64);
        let k_new = f_own.new_val(Ty::I64);
        let acc2 = f_own.new_val(Ty::I64);
        let piv2 = f_own.new_val(Ty::Ptr);
        let cold_ld = f_own.new_val(Ty::I64);
        let out = f_own.new_val(Ty::I64);

        f_own.blocks[b0.index()].insts = vec![
            Inst::Const { dst: c_bytes, ty: Ty::I64, val: cap * 64 },
            Inst::Const { dst: c_cap, ty: Ty::I64, val: cap },
            Inst::Const { dst: c_zero, ty: Ty::I64, val: 0 },
            Inst::Const { dst: c_w, ty: Ty::I64, val: 5 },
            Inst::Const { dst: c_cold, ty: Ty::I64, val: 42 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![(AbiReg::Gpr(0), Ty::I64, c_bytes)],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, ptr)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_own.blocks[b0.index()].term = Terminator::Jump(b_init);

        f_own.blocks[b_init.index()].phis = vec![
            Phi { dst: iv, ty: Ty::I64, args: vec![(b0, c_zero), (b_init, iv2)] },
        ];
        f_own.blocks[b_init.index()].insts = vec![
            Inst::IntBinImm { dst: off, ty: Ty::I64, op: IntBinOp::Shl, lhs: iv, imm: 6 },
            Inst::IntBin { dst: ep, ty: Ty::Ptr, op: IntBinOp::Add, lhs: ptr, rhs: off },
            Inst::Store { ty: Ty::I64, ptr: ep, off: 0, val: iv },
            Inst::Store { ty: Ty::I64, ptr: ep, off: 8, val: c_w },
            Inst::Store { ty: Ty::I64, ptr: ep, off: 16, val: c_cold },
            Inst::IntBinImm { dst: iv2, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ];
        f_own.blocks[b_init.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: iv2,
            rhs: c_cap,
            then_bb: b_init,
            else_bb: b_pre,
        };

        f_own.blocks[b_pre.index()].insts = vec![
            Inst::IntBin { dst: end_p, ty: Ty::Ptr, op: IntBinOp::Add, lhs: ptr, rhs: c_bytes },
        ];
        f_own.blocks[b_pre.index()].term = Terminator::Jump(b_hot);

        f_own.blocks[b_hot.index()].phis = vec![
            Phi { dst: piv, ty: Ty::Ptr, args: vec![(b_pre, ptr), (b_hot, piv2)] },
            Phi { dst: acc, ty: Ty::I64, args: vec![(b_pre, c_zero), (b_hot, acc2)] },
        ];
        f_own.blocks[b_hot.index()].insts = vec![
            Inst::Load { dst: k_ld, ty: Ty::I64, ptr: piv, off: 0 },
            Inst::Load { dst: w_ld, ty: Ty::I64, ptr: piv, off: 8 },
            Inst::IntBin { dst: k_new, ty: Ty::I64, op: IntBinOp::Add, lhs: k_ld, rhs: w_ld },
            Inst::Store { ty: Ty::I64, ptr: piv, off: 0, val: k_new },
            Inst::IntBin { dst: acc2, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: k_new },
            Inst::IntBinImm { dst: piv2, ty: Ty::Ptr, op: IntBinOp::Add, lhs: piv, imm: 64 },
        ];
        f_own.blocks[b_hot.index()].term = Terminator::BrICmp {
            ty: Ty::Ptr,
            op: ICmpOp::Ne,
            lhs: piv2,
            rhs: end_p,
            then_bb: b_hot,
            else_bb: b_done,
        };

        f_own.blocks[b_done.index()].insts = vec![
            Inst::Load { dst: cold_ld, ty: Ty::I64, ptr, off: 16 },
            Inst::IntBin { dst: out, ty: Ty::I64, op: IntBinOp::Add, lhs: acc2, rhs: cold_ld },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, ptr)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_own.blocks[b_done.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);

        let mut fns = vec![Some(f_alloc), Some(f_free), Some(f_own)];
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 8, funcs: 3, blocks: 3 }).unwrap();
        m.n_funcs = 3;
        m.names = vec!["malloc".into(), "free".into(), "single_fn_splat_update".into()];

        let stats = run_module(&mut fns, &m, 3, None);
        assert_eq!(stats.certified_hot_cold, 1, "single-fn direct-SSA splat-array must split!");
        assert_eq!(stats.accesses_rewritten, 7, "3 init stores + 2 hot loads + 1 hot store + 1 cold load");
        let f_after = fns[2].as_ref().unwrap();
        f_after.verify().expect("split single-fn splat-array must verify cleanly");
        let has_step_16 = f_after.blocks[b_hot.index()].insts.iter().any(|i| {
            matches!(*i, Inst::IntBinImm { ty: Ty::Ptr, op: IntBinOp::Add, imm: 16, .. })
        });
        assert!(has_step_16, "in-owner hot PtrIv stride must shrink 64B -> 16B!");
        let has_end_2048 = f_after.blocks[b_pre.index()].insts.iter().any(|i| {
            matches!(*i, Inst::IntBinImm { ty: Ty::Ptr, op: IntBinOp::Add, imm: 2048, .. })
        });
        assert!(has_end_2048, "in-owner EndPtr must shrink from 128*64 (8192) -> 128*16 (2048)!");
    }

    #[test]
    fn wave133_hostile_negative_box_slice_and_splat_escapes() {
        // 1. Box<[T]> escaping via external FFI (`from_raw_parts`) -> MUST REJECT!
        let (mut fns_ffi, m_ffi) = build_box_slice_module(128, true);
        assert_eq!(run_module(&mut fns_ffi, &m_ffi, 3, None).certified_hot_cold, 0);

        // 2. Direct-SSA `alloc` passed to `__rdl_realloc` -> MUST REJECT!
        // 3. Direct-SSA `alloc` with `MemCpy(src=derived)` -> MUST REJECT!
        // 4. Direct-SSA `alloc` storing derived element pointer into external memory -> MUST REJECT!
        // 5. Intra-fn `PtrIv` touching BOTH hot (`@0`) and cold (`@16`) in the same IV loop -> MUST REJECT!
        let make_direct_hostile = |mode: u8| -> (Vec<Option<SsaFn>>, ModuleBuf) {
            let ctx = concorde_gpu::MetalContext::host_only();
            let cap = 128u64;
            let mut f_alloc = SsaFn::new(0, "__rdl_alloc".into());
            let ab = f_alloc.new_block();
            let ap = f_alloc.new_val(Ty::Ptr);
            f_alloc.blocks[ab.index()].insts = vec![Inst::Const { dst: ap, ty: Ty::Ptr, val: 0 }];
            f_alloc.blocks[ab.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, ap)]);

            let mut f_realloc = SsaFn::new(1, "__rdl_realloc".into());
            let rb = f_realloc.new_block();
            f_realloc.blocks[rb.index()].term = Terminator::Ret(vec![]);

            let mut f_own = SsaFn::new(2, format!("hostile_splat_{mode}"));
            let ext_p = f_own.new_val(Ty::Ptr);
            f_own.params = vec![(AbiReg::Gpr(0), Ty::Ptr, ext_p)];
            let b0 = f_own.new_block();
            let b_hot = f_own.new_block();
            let b_done = f_own.new_block();
            f_own.blocks[b_hot.index()].loop_depth = 2;

            let c_bytes = f_own.new_val(Ty::I64);
            let c_al = f_own.new_val(Ty::I64);
            let c_zero = f_own.new_val(Ty::I64);
            let ptr = f_own.new_val(Ty::Ptr);
            let end_p = f_own.new_val(Ty::Ptr);
            let piv = f_own.new_val(Ty::Ptr);
            let acc = f_own.new_val(Ty::I64);
            let k_ld = f_own.new_val(Ty::I64);
            let cold_ld = f_own.new_val(Ty::I64);
            let acc2 = f_own.new_val(Ty::I64);
            let piv2 = f_own.new_val(Ty::Ptr);

            f_own.blocks[b0.index()].insts = vec![
                Inst::Param { dst: ext_p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Const { dst: c_bytes, ty: Ty::I64, val: cap * 64 },
                Inst::Const { dst: c_al, ty: Ty::I64, val: 8 },
                Inst::Const { dst: c_zero, ty: Ty::I64, val: 0 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(0),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, c_bytes), (AbiReg::Gpr(1), Ty::I64, c_al)],
                    rets: vec![(AbiReg::Gpr(0), Ty::Ptr, ptr)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::IntBin { dst: end_p, ty: Ty::Ptr, op: IntBinOp::Add, lhs: ptr, rhs: c_bytes },
            ];
            f_own.blocks[b0.index()].term = Terminator::Jump(b_hot);
            f_own.blocks[b_hot.index()].phis = vec![
                Phi { dst: piv, ty: Ty::Ptr, args: vec![(b0, ptr), (b_hot, piv2)] },
                Phi { dst: acc, ty: Ty::I64, args: vec![(b0, c_zero), (b_hot, acc2)] },
            ];
            let mut hot_insts = vec![Inst::Load { dst: k_ld, ty: Ty::I64, ptr: piv, off: 0 }];
            if mode == 5 {
                // Touch hot `@0` AND cold-blob `@16` (forced cold by `MemCpyDst` at `@16..64` in `b_done`)
                // inside the SAME `PtrIv` loop -> mixed-plane IV MUST be rejected!
                let sum_hc = f_own.new_val(Ty::I64);
                hot_insts.push(Inst::Load { dst: cold_ld, ty: Ty::I64, ptr: piv, off: 16 });
                hot_insts.push(Inst::IntBin { dst: sum_hc, ty: Ty::I64, op: IntBinOp::Add, lhs: k_ld, rhs: cold_ld });
                hot_insts.push(Inst::IntBin { dst: acc2, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: sum_hc });
            } else {
                hot_insts.push(Inst::IntBin { dst: acc2, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: k_ld });
            }
            hot_insts.push(Inst::IntBinImm { dst: piv2, ty: Ty::Ptr, op: IntBinOp::Add, lhs: piv, imm: 64 });
            f_own.blocks[b_hot.index()].insts = hot_insts;
            f_own.blocks[b_hot.index()].term = Terminator::BrICmp {
                ty: Ty::Ptr,
                op: ICmpOp::Ne,
                lhs: piv2,
                rhs: end_p,
                then_bb: b_hot,
                else_bb: b_done,
            };

            let mut done_insts = Vec::new();
            match mode {
                2 => done_insts.push(Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(1),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, ptr)],
                    rets: vec![],
                    lpad: None,
                    lpad_catch: false,
                }))),
                3 => done_insts.push(Inst::MemCpy { dst: ext_p, src: ptr, len: 64 }),
                4 => done_insts.push(Inst::Store { ty: Ty::Ptr, ptr: ext_p, off: 0, val: ptr }),
                5 => {
                    let p16 = f_own.new_val(Ty::Ptr);
                    done_insts.push(Inst::IntBinImm {
                        dst: p16,
                        ty: Ty::Ptr,
                        op: IntBinOp::Add,
                        lhs: ptr,
                        imm: 16,
                    });
                    done_insts.push(Inst::MemCpy { dst: p16, src: ext_p, len: 48 });
                }
                _ => {}
            }
            f_own.blocks[b_done.index()].insts = done_insts;
            f_own.blocks[b_done.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc2)]);

            let fns = vec![Some(f_alloc), Some(f_realloc), Some(f_own)];
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 8, funcs: 3, blocks: 3 }).unwrap();
            m.n_funcs = 3;
            m.names = vec!["__rdl_alloc".into(), "__rdl_realloc".into(), format!("hostile_splat_{mode}").into()];
            (fns, m)
        };

        for mode in 2..=5u8 {
            let (mut fns, m) = make_direct_hostile(mode);
            assert_eq!(
                run_module(&mut fns, &m, 3, None).certified_hot_cold,
                0,
                "hostile escape mode {mode} MUST be rejected!"
            );
        }
    }

    #[test]
    fn wave134_vec_push_bottom_tested_memcpy_split_and_live_jit() {
        // Real-Rust `Vec::with_capacity(256)` + rotated bottom-tested `for i in 0..256 { v.push(Gaussian); }`
        // with promoted `len_phi`, power-of-2 bitmask latch `(i_next & !0xff) == 0`, whole-struct 128B `MemCpy`,
        // hot-only slice scan (`px@0, py@4, pz@8, opacity@12`), and cold read (`sh[27]@124`)!
        let ctx = concorde_gpu::MetalContext::host_only();
        let make_mod = |bound_mask: u64, with_escape: bool| -> (Vec<Option<SsaFn>>, ModuleBuf) {
            let mut f_alloc = SsaFn::new(0, "__rdl_alloc".into());
            let ab = f_alloc.new_block();
            let ap = f_alloc.new_val(Ty::Ptr);
            f_alloc.blocks[ab.index()].insts = vec![Inst::Const { dst: ap, ty: Ty::Ptr, val: 0 }];
            f_alloc.blocks[ab.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, ap)]);

            let mut f_grow = SsaFn::new(1, "grow_one".into());
            let gb = f_grow.new_block();
            let gp = f_grow.new_val(Ty::Ptr);
            f_grow.params = vec![(AbiReg::Gpr(0), Ty::Ptr, gp)];
            f_grow.blocks[gb.index()].insts = vec![Inst::Param { dst: gp, ty: Ty::Ptr, reg: AbiReg::Gpr(0) }];
            f_grow.blocks[gb.index()].term = Terminator::Trap;

            // Callee 2: `scan_hot(ptr, len)` reading only hot `@0` and `@8` (16B hot out of 128B!).
            let mut f_scan = SsaFn::new(2, "scan_hot_push".into());
            let sb0 = f_scan.new_block();
            let sb_loop = f_scan.new_block();
            let sb_done = f_scan.new_block();
            let [s_base, s_end, s_piv, s_piv2] = [
                f_scan.new_val(Ty::Ptr),
                f_scan.new_val(Ty::Ptr),
                f_scan.new_val(Ty::Ptr),
                f_scan.new_val(Ty::Ptr),
            ];
            let [s_len, s_sh, s_z, s_acc, s_acc2, s_v0, s_v1, s_sum] = [
                f_scan.new_val(Ty::I64),
                f_scan.new_val(Ty::I64),
                f_scan.new_val(Ty::I64),
                f_scan.new_val(Ty::I64),
                f_scan.new_val(Ty::I64),
                f_scan.new_val(Ty::I64),
                f_scan.new_val(Ty::I64),
                f_scan.new_val(Ty::I64),
            ];
            f_scan.params = vec![(AbiReg::Gpr(0), Ty::Ptr, s_base), (AbiReg::Gpr(1), Ty::I64, s_len)];
            f_scan.blocks[sb0.index()].insts = vec![
                Inst::Param { dst: s_base, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: s_len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::IntBinImm { dst: s_sh, ty: Ty::I64, op: IntBinOp::Shl, lhs: s_len, imm: 7 },
                Inst::IntBin { dst: s_end, ty: Ty::Ptr, op: IntBinOp::Add, lhs: s_base, rhs: s_sh },
                Inst::Const { dst: s_z, ty: Ty::I64, val: 0 },
            ];
            f_scan.blocks[sb0.index()].term = Terminator::Jump(sb_loop);
            f_scan.blocks[sb_loop.index()].phis = vec![
                Phi { dst: s_piv, ty: Ty::Ptr, args: vec![(sb0, s_base), (sb_loop, s_piv2)] },
                Phi { dst: s_acc, ty: Ty::I64, args: vec![(sb0, s_z), (sb_loop, s_acc2)] },
            ];
            f_scan.blocks[sb_loop.index()].insts = vec![
                Inst::Load { dst: s_v0, ty: Ty::I64, ptr: s_piv, off: 0 },
                Inst::Load { dst: s_v1, ty: Ty::I64, ptr: s_piv, off: 8 },
                Inst::IntBin { dst: s_sum, ty: Ty::I64, op: IntBinOp::Add, lhs: s_v0, rhs: s_v1 },
                Inst::IntBin { dst: s_acc2, ty: Ty::I64, op: IntBinOp::Add, lhs: s_acc, rhs: s_sum },
                Inst::IntBinImm { dst: s_piv2, ty: Ty::Ptr, op: IntBinOp::Add, lhs: s_piv, imm: 128 },
            ];
            f_scan.blocks[sb_loop.index()].term = Terminator::BrICmp {
                ty: Ty::Ptr,
                op: ICmpOp::Ne,
                lhs: s_piv2,
                rhs: s_end,
                then_bb: sb_loop,
                else_bb: sb_done,
            };
            f_scan.blocks[sb_done.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s_acc2)]);

            // Owner 3: `owner(ext_buf)` allocates `Vec<128B>` cap=256, pushes 256 elems via MemCpy(128),
            // calls `scan_hot_push(ptr, len_next)`, reads cold `@120` of elem 42, returns `hot + cold`!
            let mut f_own = SsaFn::new(3, "owner_push_split".into());
            let b0 = f_own.new_block();
            let b_guard = f_own.new_block();
            let b_grow = f_own.new_block();
            let b_ok = f_own.new_block();
            let b_after = f_own.new_block();
            let vec_slot = f_own.new_slot(24, 8, 0);
            let tmp_slot = f_own.new_slot(128, 8, 0);
            let [ext_buf, ptr, vec_addr, tmp_addr, elem_p, ptr_ld, ptr_after, elem42_p] = [
                f_own.new_val(Ty::Ptr),
                f_own.new_val(Ty::Ptr),
                f_own.new_val(Ty::Ptr),
                f_own.new_val(Ty::Ptr),
                f_own.new_val(Ty::Ptr),
                f_own.new_val(Ty::Ptr),
                f_own.new_val(Ty::Ptr),
                f_own.new_val(Ty::Ptr),
            ];
            let [
                c_bytes, c_align, c_cap, c_zero, len_phi, cap_ld, len_next,
                off_sh, mask_v, hot_res, cold_v, total, c_cold_val,
            ] = [
                    f_own.new_val(Ty::I64),
                    f_own.new_val(Ty::I64),
                    f_own.new_val(Ty::I64),
                    f_own.new_val(Ty::I64),
                    f_own.new_val(Ty::I64),
                    f_own.new_val(Ty::I64),
                    f_own.new_val(Ty::I64),
                    f_own.new_val(Ty::I64),
                    f_own.new_val(Ty::I64),
                    f_own.new_val(Ty::I64),
                    f_own.new_val(Ty::I64),
                    f_own.new_val(Ty::I64),
                    f_own.new_val(Ty::I64),
                ];
            f_own.params = vec![(AbiReg::Gpr(0), Ty::Ptr, ext_buf)];
            f_own.blocks[b0.index()].insts = vec![
                Inst::Param { dst: ext_buf, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Const { dst: c_bytes, ty: Ty::I64, val: 256 * 128 },
                Inst::Const { dst: c_align, ty: Ty::I64, val: 8 },
                Inst::Const { dst: c_cap, ty: Ty::I64, val: 256 },
                Inst::Const { dst: c_zero, ty: Ty::I64, val: 0 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(0),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, c_bytes), (AbiReg::Gpr(1), Ty::I64, c_align)],
                    rets: vec![(AbiReg::Gpr(0), Ty::Ptr, ptr)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::SlotStore { ty: Ty::I64, slot: vec_slot, off: 0, val: c_cap },
                Inst::SlotStore { ty: Ty::Ptr, slot: vec_slot, off: 8, val: ptr },
                Inst::StackAddr { dst: tmp_addr, slot: tmp_slot, off: 0 },
            ];
            f_own.blocks[b0.index()].term = Terminator::Jump(b_guard);
            f_own.blocks[b_guard.index()].phis = vec![Phi {
                dst: len_phi,
                ty: Ty::I64,
                args: vec![(b0, c_zero), (b_ok, len_next)],
            }];
            f_own.blocks[b_guard.index()].insts = vec![
                Inst::SlotLoad { dst: cap_ld, ty: Ty::I64, slot: vec_slot, off: 0 },
                Inst::IntBinImm { dst: c_cold_val, ty: Ty::I64, op: IntBinOp::Add, lhs: len_phi, imm: 1000 },
                Inst::SlotStore { ty: Ty::I64, slot: tmp_slot, off: 0, val: len_phi },
                Inst::SlotStore { ty: Ty::I64, slot: tmp_slot, off: 8, val: c_cold_val },
                Inst::SlotStore { ty: Ty::I64, slot: tmp_slot, off: 120, val: c_cold_val },
            ];
            f_own.blocks[b_guard.index()].term = Terminator::BrICmp {
                ty: Ty::I64,
                op: ICmpOp::Eq,
                lhs: len_phi,
                rhs: cap_ld,
                then_bb: b_grow,
                else_bb: b_ok,
            };
            f_own.blocks[b_grow.index()].insts = vec![
                Inst::StackAddr { dst: vec_addr, slot: vec_slot, off: 0 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(1),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, vec_addr)],
                    rets: vec![],
                    lpad: None,
                    lpad_catch: false,
                })),
            ];
            f_own.blocks[b_grow.index()].term = Terminator::Jump(b_ok);
            f_own.blocks[b_ok.index()].insts = vec![
                Inst::SlotLoad { dst: ptr_ld, ty: Ty::Ptr, slot: vec_slot, off: 8 },
                Inst::IntBinImm { dst: off_sh, ty: Ty::I64, op: IntBinOp::Shl, lhs: len_phi, imm: 7 },
                Inst::IntBin { dst: elem_p, ty: Ty::Ptr, op: IntBinOp::Add, lhs: ptr_ld, rhs: off_sh },
                Inst::MemCpy { dst: elem_p, src: tmp_addr, len: 128 },
                Inst::IntBinImm { dst: len_next, ty: Ty::I64, op: IntBinOp::Add, lhs: len_phi, imm: 1 },
                Inst::IntBinImm { dst: mask_v, ty: Ty::I64, op: IntBinOp::And, lhs: len_next, imm: bound_mask },
            ];
            f_own.blocks[b_ok.index()].term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::Eq,
                lhs: mask_v,
                imm: 0,
                then_bb: b_guard,
                else_bb: b_after,
            };
            let mut after_insts = vec![
                Inst::SlotLoad { dst: ptr_after, ty: Ty::Ptr, slot: vec_slot, off: 8 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(2),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, ptr_after), (AbiReg::Gpr(1), Ty::I64, len_next)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, hot_res)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::IntBinImm { dst: elem42_p, ty: Ty::Ptr, op: IntBinOp::Add, lhs: ptr_after, imm: 42 * 128 },
                Inst::Load { dst: cold_v, ty: Ty::I64, ptr: elem42_p, off: 120 },
                Inst::IntBin { dst: total, ty: Ty::I64, op: IntBinOp::Add, lhs: hot_res, rhs: cold_v },
            ];
            if with_escape {
                after_insts.push(Inst::Store { ty: Ty::Ptr, ptr: ext_buf, off: 0, val: ptr_after });
            }
            f_own.blocks[b_after.index()].insts = after_insts;
            f_own.blocks[b_after.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, total)]);

            let fns = vec![Some(f_alloc), Some(f_grow), Some(f_scan), Some(f_own)];
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 8, funcs: 4, blocks: 8 }).unwrap();
            m.n_funcs = 4;
            m.names = vec![
                "__rdl_alloc".into(),
                "grow_one".into(),
                "scan_hot_push".into(),
                "owner_push_split".into(),
            ];
            (fns, m)
        };

        // 1. Positive case: bound = 256 == cap (`!0xff`), zero escape -> MUST split 128B -> 16B hot + 112B cold!
        let (mut fns_ok, m_ok) = make_mod(!0xffu64, false);
        let st = run_module(&mut fns_ok, &m_ok, 3, None);
        assert_eq!(st.certified_hot_cold, 1, "rotated Vec::push MemCpy(128) must certify & split!");
        let scan_f = fns_ok[2].as_ref().unwrap();
        let has_stride16 = scan_f.blocks.iter().any(|b| {
            b.insts
                .iter()
                .any(|i| matches!(*i, Inst::IntBinImm { ty: Ty::Ptr, op: IntBinOp::Add, imm: 16, .. }))
        });
        assert!(has_stride16, "scan_hot_push must compress stride 128 B -> 16 B!");
        let own_f = fns_ok[3].as_ref().unwrap();
        let memcpy_lens: Vec<u32> = own_f
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter_map(|i| match *i {
                Inst::MemCpy { len, .. } => Some(len),
                _ => None,
            })
            .collect();
        assert!(
            (2..=3).contains(&memcpy_lens.len())
                && memcpy_lens.contains(&16)
                && memcpy_lens.iter().sum::<u32>() == 128,
            "whole-struct 128B MemCpy must split cleanly into 16B hot + 112B cold runs, got {memcpy_lens:?}"
        );

        // 2. Hostile negative #1: loop bound 512 > cap 256 (`!0x1ff`) -> grow_one IS reachable -> MUST reject!
        let (mut fns_over, m_over) = make_mod(!0x1ffu64, false);
        assert_eq!(
            run_module(&mut fns_over, &m_over, 3, None).certified_hot_cold,
            0,
            "bound 512 > cap 256 can reach grow_one and MUST be rejected!"
        );

        // 3. Hostile negative #2: ptr escapes to ext_buf -> MUST reject!
        let (mut fns_esc, m_esc) = make_mod(!0xffu64, true);
        assert_eq!(
            run_module(&mut fns_esc, &m_esc, 3, None).certified_hot_cold,
            0,
            "escaped Vec pointer MUST be rejected!"
        );
    }

    #[test]
    fn wave136_vec_br_icmp_imm_reordered_layout_and_ptridx_split() {
        // Exercises Wave 136 `I-04b` widenings:
        // 1. Reordered 24B `Vec<T>` layout `(ptr@0, cap@8, len@16)` (Rust niche-reordered `RawVec`).
        // 2. Constant-folded `Terminator::BrICmpImm { op: Eq, lhs: len, imm: 256 }` dead-grow guard.
        // 3. `Inst::PtrIdx` + `Inst::LoadIdx` hot scan in an exclusive closed-world callee!
        let ctx = concorde_gpu::MetalContext::host_only();

        let make_mod = |loop_bound: u64, bad_scale: bool| -> (Vec<Option<SsaFn>>, ModuleBuf) {
            let mut f_alloc = SsaFn::new(0, "__rdl_alloc".into());
            let ab0 = f_alloc.new_block();
            let [asz, aal] = [f_alloc.new_val(Ty::I64), f_alloc.new_val(Ty::I64)];
            let aret = f_alloc.new_val(Ty::Ptr);
            f_alloc.params = vec![(AbiReg::Gpr(0), Ty::I64, asz), (AbiReg::Gpr(1), Ty::I64, aal)];
            f_alloc.blocks[ab0.index()].insts = vec![
                Inst::Param { dst: asz, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: aal, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Bitcast { dst: aret, dst_ty: Ty::Ptr, src: asz },
            ];
            f_alloc.blocks[ab0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, aret)]);

            let mut f_grow = SsaFn::new(1, "grow_one".into());
            let gb0 = f_grow.new_block();
            let gv = f_grow.new_val(Ty::Ptr);
            f_grow.params = vec![(AbiReg::Gpr(0), Ty::Ptr, gv)];
            f_grow.blocks[gb0.index()].insts = vec![Inst::Param { dst: gv, ty: Ty::Ptr, reg: AbiReg::Gpr(0) }];
            f_grow.blocks[gb0.index()].term = Terminator::Ret(vec![]);

            // Exclusive callee scanning hot fields at +0 and +8 via `LoadIdx` + `PtrIdx`!
            let mut f_scan = SsaFn::new(2, "scan_hot_ptridx".into());
            let sb0 = f_scan.new_block();
            let sb1 = f_scan.new_block();
            let sb2 = f_scan.new_block();
            let sbase = f_scan.new_val(Ty::Ptr);
            let sbase_p8 = f_scan.new_val(Ty::Ptr);
            let [slen, sc0, si, sacc, soff, sf0, sf1, s1, s2, si_next] = [
                f_scan.new_val(Ty::I64),
                f_scan.new_val(Ty::I64),
                f_scan.new_val(Ty::I64),
                f_scan.new_val(Ty::I64),
                f_scan.new_val(Ty::I64),
                f_scan.new_val(Ty::I64),
                f_scan.new_val(Ty::I64),
                f_scan.new_val(Ty::I64),
                f_scan.new_val(Ty::I64),
                f_scan.new_val(Ty::I64),
            ];
            f_scan.params = vec![(AbiReg::Gpr(0), Ty::Ptr, sbase), (AbiReg::Gpr(1), Ty::I64, slen)];
            f_scan.blocks[sb0.index()].insts = vec![
                Inst::Param { dst: sbase, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: slen, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Const { dst: sc0, ty: Ty::I64, val: 0 },
                Inst::IntBinImm { dst: sbase_p8, ty: Ty::Ptr, op: IntBinOp::Add, lhs: sbase, imm: 8 },
            ];
            f_scan.blocks[sb0.index()].term = Terminator::Jump(sb1);
            f_scan.blocks[sb1.index()].phis = vec![
                Phi { dst: si, ty: Ty::I64, args: vec![(sb0, sc0), (sb1, si_next)] },
                Phi { dst: sacc, ty: Ty::I64, args: vec![(sb0, sc0), (sb1, s2)] },
            ];
            let scale = if bad_scale { 3 } else { 0 };
            f_scan.blocks[sb1.index()].insts = vec![
                Inst::IntBinImm { dst: soff, ty: Ty::I64, op: IntBinOp::Shl, lhs: si, imm: 7 },
                Inst::LoadIdx { dst: sf0, ty: Ty::I64, base: sbase, idx: soff, scale },
                Inst::LoadIdx { dst: sf1, ty: Ty::I64, base: sbase_p8, idx: soff, scale: 0 },
                Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: sacc, rhs: sf0 },
                Inst::IntBin { dst: s2, ty: Ty::I64, op: IntBinOp::Add, lhs: s1, rhs: sf1 },
                Inst::IntBinImm { dst: si_next, ty: Ty::I64, op: IntBinOp::Add, lhs: si, imm: 1 },
            ];
            f_scan.blocks[sb1.index()].term = Terminator::BrICmp {
                ty: Ty::I64,
                op: ICmpOp::ULt,
                lhs: si_next,
                rhs: slen,
                then_bb: sb1,
                else_bb: sb2,
            };
            f_scan.blocks[sb2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s2)]);

            // Owner with reordered `(ptr@0, cap@8, len@16)` layout + `BrICmpImm(Eq, len, 256)` guard + `PtrIdx` init!
            let mut f_own = SsaFn::new(3, "owner_w136_reordered_vec".into());
            let b0 = f_own.new_block();
            let b_guard = f_own.new_block();
            let b_grow = f_own.new_block();
            let b_ok = f_own.new_block();
            let b_after = f_own.new_block();
            let vec_slot = f_own.new_slot(24, 8, 0);
            let [ptr, ptr_ld, vec_addr, elem_p, ptr_after, elem10_p] = [
                f_own.new_val(Ty::Ptr),
                f_own.new_val(Ty::Ptr),
                f_own.new_val(Ty::Ptr),
                f_own.new_val(Ty::Ptr),
                f_own.new_val(Ty::Ptr),
                f_own.new_val(Ty::Ptr),
            ];
            let [c_bytes, c_align, c_cap, c_zero, len_phi, off_sh, len_next, hot_res, cold_v, total] = [
                f_own.new_val(Ty::I64),
                f_own.new_val(Ty::I64),
                f_own.new_val(Ty::I64),
                f_own.new_val(Ty::I64),
                f_own.new_val(Ty::I64),
                f_own.new_val(Ty::I64),
                f_own.new_val(Ty::I64),
                f_own.new_val(Ty::I64),
                f_own.new_val(Ty::I64),
                f_own.new_val(Ty::I64),
            ];
            f_own.blocks[b0.index()].insts = vec![
                Inst::Const { dst: c_bytes, ty: Ty::I64, val: 256 * 128 },
                Inst::Const { dst: c_align, ty: Ty::I64, val: 8 },
                Inst::Const { dst: c_cap, ty: Ty::I64, val: 256 },
                Inst::Const { dst: c_zero, ty: Ty::I64, val: 0 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(0),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, c_bytes), (AbiReg::Gpr(1), Ty::I64, c_align)],
                    rets: vec![(AbiReg::Gpr(0), Ty::Ptr, ptr)],
                    lpad: None,
                    lpad_catch: false,
                })),
                // Reordered Vec layout: ptr @ 0, cap @ 8!
                Inst::SlotStore { ty: Ty::Ptr, slot: vec_slot, off: 0, val: ptr },
                Inst::SlotStore { ty: Ty::I64, slot: vec_slot, off: 8, val: c_cap },
            ];
            f_own.blocks[b0.index()].term = Terminator::Jump(b_guard);
            f_own.blocks[b_guard.index()].phis = vec![Phi {
                dst: len_phi,
                ty: Ty::I64,
                args: vec![(b0, c_zero), (b_ok, len_next)],
            }];
            f_own.blocks[b_guard.index()].term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::Eq,
                lhs: len_phi,
                imm: 256,
                then_bb: b_grow,
                else_bb: b_ok,
            };
            f_own.blocks[b_grow.index()].insts = vec![
                Inst::StackAddr { dst: vec_addr, slot: vec_slot, off: 0 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(1),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, vec_addr)],
                    rets: vec![],
                    lpad: None,
                    lpad_catch: false,
                })),
            ];
            f_own.blocks[b_grow.index()].term = Terminator::Jump(b_ok);
            f_own.blocks[b_ok.index()].insts = vec![
                Inst::SlotLoad { dst: ptr_ld, ty: Ty::Ptr, slot: vec_slot, off: 0 },
                Inst::IntBinImm { dst: off_sh, ty: Ty::I64, op: IntBinOp::Shl, lhs: len_phi, imm: 7 },
                Inst::PtrIdx { dst: elem_p, base: ptr_ld, idx: off_sh, scale: 0 },
                Inst::Store { ty: Ty::I64, ptr: elem_p, off: 0, val: len_phi },
                Inst::Store { ty: Ty::I64, ptr: elem_p, off: 8, val: len_phi },
                Inst::Store { ty: Ty::I64, ptr: elem_p, off: 120, val: len_phi },
                Inst::IntBinImm { dst: len_next, ty: Ty::I64, op: IntBinOp::Add, lhs: len_phi, imm: 1 },
            ];
            f_own.blocks[b_ok.index()].term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::ULt,
                lhs: len_next,
                imm: loop_bound,
                then_bb: b_guard,
                else_bb: b_after,
            };
            f_own.blocks[b_after.index()].insts = vec![
                Inst::SlotLoad { dst: ptr_after, ty: Ty::Ptr, slot: vec_slot, off: 0 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(2),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, ptr_after), (AbiReg::Gpr(1), Ty::I64, len_next)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, hot_res)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::IntBinImm { dst: elem10_p, ty: Ty::Ptr, op: IntBinOp::Add, lhs: ptr_after, imm: 10 * 128 },
                Inst::Load { dst: cold_v, ty: Ty::I64, ptr: elem10_p, off: 120 },
                Inst::IntBin { dst: total, ty: Ty::I64, op: IntBinOp::Add, lhs: hot_res, rhs: cold_v },
            ];
            f_own.blocks[b_after.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, total)]);

            let fns = vec![Some(f_alloc), Some(f_grow), Some(f_scan), Some(f_own)];
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 8, funcs: 4, blocks: 8 }).unwrap();
            m.n_funcs = 4;
            m.names = vec![
                "__rdl_alloc".into(),
                "grow_one".into(),
                "scan_hot_ptridx".into(),
                "owner_w136_reordered_vec".into(),
            ];
            (fns, m)
        };

        // 1. Positive: reordered `(ptr@0, cap@8)` + `BrICmpImm(256)` + `PtrIdx` + `LoadIdx` MUST split!
        let (mut fns_ok, m_ok) = make_mod(256, false);
        let st = run_module(&mut fns_ok, &m_ok, 3, None);
        assert_eq!(st.certified_hot_cold, 1, "reordered Vec + BrICmpImm + PtrIdx/LoadIdx MUST certify & split!");
        let scan_f = fns_ok[2].as_ref().unwrap();
        assert!(
            !scan_f.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i, Inst::LoadIdx { .. }))),
            "callee LoadIdx must be rewritten to plane-dense Load with PtrIdx(scale=4)!"
        );
        assert!(
            scan_f.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i, Inst::PtrIdx { scale: 4, .. }))),
            "callee hot plane (16B stride) must use single-insn PtrIdx(scale=4)!"
        );
        let own_f = fns_ok[3].as_ref().unwrap();
        assert!(
            matches!(own_f.blocks[1].term, Terminator::Jump(_)),
            "dead BrICmpImm(256) grow guard MUST be folded to unconditional Jump!"
        );

        // 2. Hostile negative #1: loop bound 512 > cap 256 -> MUST reject!
        let (mut fns_over, m_over) = make_mod(512, false);
        assert_eq!(run_module(&mut fns_over, &m_over, 3, None).certified_hot_cold, 0);

        // 3. Hostile negative #2: LoadIdx with non-zero scale -> MUST reject!
        let (mut fns_sc, m_sc) = make_mod(256, true);
        assert_eq!(run_module(&mut fns_sc, &m_sc, 3, None).certified_hot_cold, 0);
    }
}
