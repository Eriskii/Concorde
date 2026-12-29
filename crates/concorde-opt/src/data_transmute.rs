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

use crate::attrs::FnAttrs;
use crate::ir::{
    AbiReg, BlockId, CallTarget, DomTree, ICmpOp, Inst, IntBinOp, Phi, SsaFn, Terminator, Ty, Val,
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
}
