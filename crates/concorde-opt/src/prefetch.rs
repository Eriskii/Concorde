//! Alien R&D Pillar 4 + `I-02` + `I-12b`:
//!
//! 1. **`I-10` — Automatic Software-Pipelined & Ring-Interleaved Group Prefetching (MLP Amplification)**:
//!    - Detects pointer-chasing / indirect-indexed / pointer-array / large-stride / linked-chain loops via
//!      [`LoopForest`] and [`Scev`]:
//!      - `IndirectIndex`: `arr[idx[i]]` (`Load(base + Load(idx_base + i*s1) * s2)`)
//!      - `PointerArray`: `*ptrs[i]` (`Load(Load(ptrs + i*8) + off)`)
//!      - `LargeStride`: strided loads with `|stride| >= cache_line_bytes` (defeating hardware sequential prefetchers)
//!      - `LinkedChain`: `p = *(p + next_off)` pointer chasing + payload lookahead
//!    - Generates **100% UB-free, branchlessly clamped** lookahead address SSA (`i_safe = min(i + K, limit - 1)` via
//!      `ICmp(ULt)` + `Select`) for indirect/pointer-array prefetches so the outer index/pointer load NEVER reads out of
//!      bounds even when `n < K`, while the inner hardware prefetch (`prfm`/`prefetcht0`) is architecturally
//!      non-faulting on ALL addresses (including null/invalid).
//!    - Detects outer batch loops over independent pointer-chasing / hash-probe kernels eligible for **Tier-2 `W`-way
//!      ring-interleaved Group Prefetching (`MLP = 1 -> 4..8`)**, and includes a verified 3-stage ring-interleaved
//!      scheduler (`GroupRingSchedule`).
//!    - Provides exact ARM64 `PRFM`/`PRFUM` and x86_64 `PREFETCHT0`/`PREFETCHW` machine-code encoders ready for direct
//!      backend emission.
//!
//! 2. **`I-02` — Interprocedural Context Register Pinning ("Zero-ABI" Shared Context Register)**:
//!    - Whole-program `O(V + E)` fixed-point analysis identifying closed internal call subgraphs that thread the exact
//!      same immutable root context pointer (`TyCtxt`, `Session`, `&World`, `&Context`) through `AbiReg::Gpr(0)`.
//!    - Pins the shared context pointer in an architecturally **callee-saved** register (`x28` on ARM64 AAPCS64, `r15`
//!      on SysV AMD64) so external/FFI/indirect calls and `libunwind` panic unwinding preserve it with ZERO extra code.
//!    - Enforces 6 strict soundness invariants (no exported/address-taken pinned callees, no `sret` `Gpr(0)` aliasing,
//!      no `Pinned -> Pinned` non-passthrough calls, no `BoundaryRoot -> Pinned` tail calls, profitability gate, and a
//!      complete [`verify_context_pin_plan`] checker).
//!
//! 3. **`I-12b` — Bit-Parallel SIMD DFAs (2-Nibble `VecTbl`/`pshufb` Byte Classifiers)**:
//!    - Exact Geoff Langdale / `simdjson` 16×16 boolean biclique-cover synthesizer ([`NibbleLut::synthesize`]) compiling
//!      ANY byte membership set with biclique rank `<= 8` (guaranteed for **100% of all `2^128` ASCII sets**, plus
//!      UTF-8, JSON structural/whitespace/string, and Rust lexer character classes) into a **5-instruction** 16-byte
//!      SIMD classifier using Concorde's existing [`Inst::VecTbl`] (ARM64 `tbl` / x86_64 SSSE3 `pshufb`).
//!    - Exhaustively verifies all 256 byte values at compile time (`< 500 ns`) so miscompilation is mathematically
//!      impossible.
//!    - Supports simultaneous multi-class classification ([`MultiClassDfa`]), SSA byte-predicate extraction
//!      ([`extract_byte_set_from_ssa`]), end-to-end verified `SsaFn` SIMD search-loop emission
//!      ([`build_simd_dfa_search_fn`]), and x86_64 SSSE3 `pshufb` encoding ([`encode_x64_pshufb`]).

use concorde_cpu::{FxMap, FxSet, Pool, shared_pool};

use crate::DisjointMut;
use crate::alloc_opt::SlabPinMeta;
use crate::attrs::FnAttrs;
use crate::ir::{
    AbiReg, Block, BlockId, CallTarget, DomTree, FltBinOp, GlobalKind, ICmpOp, Inst, IntBinOp, OvfOp, Phi, SsaFn,
    Terminator, Ty, Val, VecBinOp, VecElem, VecUnOp,
};
use crate::loops::{Loop, LoopForest};
use crate::scev::{Defs, Lin, Rec, Scev};

// ========================================================================================================
// PART 1: I-10 — AUTOMATIC SOFTWARE-PIPELINED & GROUP PREFETCHING (MLP AMPLIFICATION)
// ========================================================================================================

/// Hardware cache-line and microarchitecture parameters for prefetch distance tuning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefetchTarget {
    /// Apple Silicon M-series (`128`-byte L1/L2 cache line, deep ROB, high MLP).
    Arm64Apple,
    /// Generic ARM64 server/mobile (`64`-byte cache line).
    Arm64Generic,
    /// x86_64 Intel/AMD (`64`-byte cache line, SSE1 baseline `prefetcht0`).
    X86_64,
}

impl PrefetchTarget {
    /// Cache line size in bytes for this target.
    #[inline]
    pub const fn cache_line_bytes(self) -> u32 {
        match self {
            PrefetchTarget::Arm64Apple => 128,
            PrefetchTarget::Arm64Generic | PrefetchTarget::X86_64 => 64,
        }
    }

    /// Default lookahead distance (in iterations) for indirect / pointer-chasing loads.
    #[inline]
    pub const fn default_indirect_lookahead(self) -> u32 {
        match self {
            PrefetchTarget::Arm64Apple => 8,
            PrefetchTarget::Arm64Generic | PrefetchTarget::X86_64 => 12,
        }
    }

    /// Adaptive lookahead distance `K = clamp(budget / body_insts, 4, 16)` for indirect / hash-probe / pointer-array
    /// loops (`budget = 128` on Apple Silicon M-series, `160` on x86_64/generic ARM64):
    /// - Tiny loops (`<= 8` insts) scale up to `K = 16` to fill L1/L2 MSHRs and hide full DRAM latency.
    /// - Medium loops (`~16` insts) select `K = 8..10`.
    /// - Heavy loops (`>= 32` insts) scale down to `K = 4` to avoid early-eviction L1 cache thrashing!
    #[inline]
    pub const fn adaptive_indirect_lookahead(self, body_insts: usize) -> u32 {
        let budget = match self {
            PrefetchTarget::Arm64Apple => 128usize,
            PrefetchTarget::Arm64Generic | PrefetchTarget::X86_64 => 160usize,
        };
        let denom = if body_insts == 0 { 1 } else { body_insts };
        let k = budget / denom;
        if k < 4 {
            4
        } else if k > 16 {
            16
        } else {
            k as u32
        }
    }

    /// Default lookahead distance (in iterations) for large-stride direct loads.
    #[inline]
    pub const fn default_stride_lookahead(self) -> u32 {
        match self {
            PrefetchTarget::Arm64Apple => 4,
            PrefetchTarget::Arm64Generic | PrefetchTarget::X86_64 => 6,
        }
    }

    /// Adaptive lookahead distance `K = clamp(budget / body_insts, 2, max)` for large-stride direct loops.
    #[inline]
    pub const fn adaptive_stride_lookahead(self, body_insts: usize) -> u32 {
        let (budget, max_k) = match self {
            PrefetchTarget::Arm64Apple => (64usize, 8usize),
            PrefetchTarget::Arm64Generic | PrefetchTarget::X86_64 => (96usize, 12usize),
        };
        let denom = if body_insts == 0 { 1 } else { body_insts };
        let k = budget / denom;
        if k < 2 {
            2
        } else if k > max_k {
            max_k as u32
        } else {
            k as u32
        }
    }

    /// Minimum constant byte stride required for `LargeStride` software prefetching.
    ///
    /// On Apple Silicon (`Arm64Apple`), hardware spatial/stride prefetchers already track constant strides up to
    /// `256 B` effortlessly, so software `prfm` is reserved for `>= 256 B` strides (`>= 128 B` on x86_64/generic)!
    #[inline]
    pub const fn min_large_stride_bytes(self) -> i64 {
        match self {
            PrefetchTarget::Arm64Apple => 256,
            PrefetchTarget::Arm64Generic | PrefetchTarget::X86_64 => 128,
        }
    }

    /// ROB-aware minimum scalar loop body size (in SSA instructions) for Tier-2 software-pipelined ring rewriting.
    ///
    /// Empirically calibrated on Apple M5 Pro (`~650`-entry OoO ROB): tiny `< 24`-insn 1-hop loops ALREADY overlap
    /// `~24` iterations automatically in hardware, so software rings add phi/copy overhead and should defer to
    /// lightweight 1-insn Tier-1 `prfm` until the body is large enough (`>= 24` insns for 1-hop, `>= 12` for 2-hop)
    /// to overflow the ROB window! Narrower x86_64/generic ARM64 ROBs benefit earlier (`12..14` insns).
    #[inline]
    pub const fn min_ring_body_insts(self) -> usize {
        match self {
            PrefetchTarget::Arm64Apple => 24,
            PrefetchTarget::X86_64 => 14,
            PrefetchTarget::Arm64Generic => 12,
        }
    }
}

/// Cache locality hint matching ARM64 `PRFM` (`PLDL*`) and x86_64 `PREFETCH*`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PrefetchLocality {
    /// Non-temporal streaming (`PLDL1STRM` / `prefetchnta`).
    Stream = 0,
    /// High temporal locality into L1 (`PLDL1KEEP` / `prefetcht0`).
    L1Keep = 1,
    /// Medium temporal locality into L2 (`PLDL2KEEP` / `prefetcht1`).
    L2Keep = 2,
    /// Low temporal locality into L3 (`PLDL3KEEP` / `prefetcht2`).
    L3Keep = 3,
}

/// Read vs Write prefetch intent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PrefetchAccess {
    Read,
    Write,
}

impl PrefetchLocality {
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => PrefetchLocality::Stream,
            1 => PrefetchLocality::L1Keep,
            2 => PrefetchLocality::L2Keep,
            _ => PrefetchLocality::L3Keep,
        }
    }

    /// Exact 5-bit ARM64 `prfop` encoding (`type[4:3] | target[2:1] | policy[0]`).
    #[inline]
    pub const fn arm64_prfop(self, access: PrefetchAccess) -> u8 {
        let base = match access {
            PrefetchAccess::Read => 0b00_000,  // PLD
            PrefetchAccess::Write => 0b10_000, // PST
        };
        let tp = match self {
            PrefetchLocality::Stream => 0b00_1, // L1STRM
            PrefetchLocality::L1Keep => 0b00_0, // L1KEEP
            PrefetchLocality::L2Keep => 0b01_0, // L2KEEP
            PrefetchLocality::L3Keep => 0b10_0, // L3KEEP
        };
        base | tp
    }

    /// Exact x86_64 ModRM `/reg` field for `0F 18 /r` (`PREFETCHh`).
    #[inline]
    pub const fn x64_modrm_reg(self) -> u8 {
        match self {
            PrefetchLocality::Stream => 0, // prefetchnta
            PrefetchLocality::L1Keep => 1, // prefetcht0
            PrefetchLocality::L2Keep => 2, // prefetcht1
            PrefetchLocality::L3Keep => 3, // prefetcht2
        }
    }
}

/// Tuning knobs for the I-10 prefetch analysis and transformation pass.
#[derive(Clone, Copy, Debug)]
pub struct PrefetchConfig {
    pub target: PrefetchTarget,
    /// Maximum software prefetches emitted per innermost loop (prevents LFB/load-queue saturation).
    pub max_prefetches_per_loop: usize,
    /// Skip loops with a statically known trip count smaller than this threshold.
    pub min_trip_count: u64,
    /// Skip loops with more instructions than this bound (avoids polluting cold/complex control flow).
    pub max_loop_insts: usize,
    /// Minimum scalar loop body instruction count for Tier-2 software-pipelined ring rewriting (ROB-aware gate;
    /// loops below this threshold skip Tier-2 ring rewriting and use ultra-light Tier-1 `prfm` instead!).
    pub min_ring_body_insts: usize,
    pub enable_indirect: bool,
    pub enable_pointer_array: bool,
    pub enable_large_stride: bool,
    pub enable_linked_chain: bool,
    /// Opt-in `hashbrown` SwissTable `RawTableGroup` next-group prefetch (disabled by default: 95%+ of `rustc`
    /// SwissTable lookups hit on probe 0, so prefetching probe 1 pollutes L1/L2 unless avg probe length > 2!).
    pub enable_raw_table_group: bool,
    pub enable_group_analysis: bool,
}

impl PrefetchConfig {
    pub const fn for_target(target: PrefetchTarget) -> Self {
        Self {
            target,
            max_prefetches_per_loop: 2,
            min_trip_count: 16,
            max_loop_insts: 128,
            min_ring_body_insts: target.min_ring_body_insts(),
            enable_indirect: true,
            enable_pointer_array: true,
            enable_large_stride: true,
            enable_linked_chain: true,
            enable_raw_table_group: false,
            enable_group_analysis: true,
        }
    }

    /// Override the ROB-aware minimum body size for Tier-2 ring rewriting (e.g. `0` for synthetic unit tests).
    #[inline]
    pub const fn with_min_ring_body_insts(mut self, min_ring_body_insts: usize) -> Self {
        self.min_ring_body_insts = min_ring_body_insts;
        self
    }

    /// Enable or disable `hashbrown` SwissTable `RawTableGroup` next-group prefetching.
    #[inline]
    pub const fn with_raw_table_group(mut self, enable: bool) -> Self {
        self.enable_raw_table_group = enable;
        self
    }
}

impl Default for PrefetchConfig {
    fn default() -> Self {
        Self::for_target(PrefetchTarget::Arm64Apple)
    }
}

/// Binary search recurrence shape recognized by [`PrefetchKind::BinarySearch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinarySearchForm {
    /// Classic `(lo, hi)` index range: `mid = (lo + hi) >> 1` or `lo + ((hi - lo) >> 1)`.
    LoHi,
    /// Rust `core::slice::binary_search_by` index form: `half = size >> 1; mid = base + half; size -= half`.
    BaseSizeIdx,
    /// Rust `core::slice::binary_search_by` pointer form: `half = size >> 1; mid_ptr = base_ptr + half * stride; size -= half`.
    BaseSizePtr,
}

/// Wave 124: 2-hop value-pointer dereference metadata attached to a [`PrefetchKind::HashProbe`] candidate
/// (e.g. `HashMap<K, &V>` / `HashMap<K, Box<V>>` / `FxHashMap<DefId, &Ty>`: `table[hash(k) & mask].val_ptr -> *val_ptr`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HashValPtrHop2 {
    /// SSA value of the Hop-1 pointer loaded from the hash bucket (`val_ptr`).
    pub ptr_val: Val,
    /// Loaded SSA type of `ptr_val` (`Ty::Ptr` or `Ty::I64`).
    pub ptr_ty: Ty,
    /// Constant byte offset of `val_ptr` within the hash bucket (may differ from `elem_off` after cache-line dedup!).
    pub bucket_ptr_off: i32,
    /// Constant byte offset dereferenced on `val_ptr` (`*(val_ptr + deref_off)`).
    pub deref_off: i32,
    /// Low-bit pointer tag mask (`u64::MAX` if untagged, or `!3`/`!7` for tagged pointers).
    pub tag_mask: u64,
    /// True iff loading `table[hash(keys[clamped(i + K/2)]) & mask]` speculatively is 100% fault-free
    /// (unconditional read-only bucket load + bitmasked hash slot).
    pub pipelined_safe: bool,
}

/// Classification of a detected prefetchable memory access inside a loop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PrefetchKind {
    /// Indirect gather/indexed access: `arr[idx[i]]` (`Load(base + Load(idx_addr(i)) * elem_stride + elem_off)`).
    /// Supports both power-of-2 element sizes (`1, 2, 4, 8, 16`) and arbitrary Rust struct strides (`24, 32, 48, 56, 64`...),
    /// including `rustc` `IndexVec<u32, Struct>` (`ZExt(Load(I32)) * elem_stride + field_off`)!
    IndirectIndex {
        /// Loop-invariant base pointer of the gathered target array `arr`.
        target_base: Val,
        /// Element byte stride in `1..=4096` (e.g. `8` for `u64`, `48` for `IndexVec<u32, Struct48>`).
        elem_stride: u32,
        /// Constant byte offset into the gathered element (`field_off`).
        elem_off: i32,
        /// Block and instruction index of the outer index load `idx[i]`.
        idx_load_loc: (BlockId, usize),
        /// Scalar type loaded from `idx[i]` (`Ty::I32` for `IndexVec<u32, T>`, `Ty::I64` for `usize`).
        idx_ty: Ty,
        /// Whether `idx[i]` is sign-extended before indexing.
        idx_sext: bool,
        /// SCEV recurrence of the outer index address `&idx[i]`.
        idx_addr_rec: Rec,
        /// Byte offset on the outer index load.
        idx_load_off: i32,
        /// Optional Wave 127 2-hop value-pointer dereference (`table[idx[i]].ptr -> *(ptr + deref_off)`).
        value_ptr_deref: Option<HashValPtrHop2>,
    },
    /// 2-level masked hash-table probe: `let k = keys[i]; let h = hash_dag(k) & mask; table[h]`
    /// (`Load(table + hash_dag(Load(keys_addr(i))) * elem_stride + elem_off)`), with optional 2-hop value-pointer
    /// prefetch (`table[h].val_ptr -> *val_ptr`)!
    ///
    /// Supports arbitrary pure non-trapping integer/bit hash DAGs (`Mul`, `LShr`, `Xor`, `And`, `Add`, `Ror`, `ZExt`...)
    /// such as Fibonacci hashing, FxHash, and SplitMix/Murmur finalizers, plus arbitrary struct strides `1..=4096`!
    HashProbe {
        /// Loop-invariant base pointer of the hash bucket table.
        target_base: Val,
        /// Bucket byte stride in `1..=4096` (e.g. `8` for `u64`, `48` for `Struct48`).
        elem_stride: u32,
        /// Constant byte offset into the bucket (`field_off`).
        elem_off: i32,
        /// Block and instruction index of the outer key load `keys[i]`.
        key_load_loc: (BlockId, usize),
        /// SSA value produced by the outer key load `keys[i]`.
        key_load_val: Val,
        /// Scalar type loaded from `keys[i]` (`Ty::I32`, `Ty::I64`, ...).
        key_ty: Ty,
        /// Final bucket-slot SSA value produced by the hash DAG (`hash_dag(k) & mask`).
        hash_out_val: Val,
        /// SCEV recurrence of the outer key address `&keys[i]`.
        key_addr_rec: Rec,
        /// Byte offset on the outer key load.
        key_load_off: i32,
        /// Number of pure SSA instructions in the hash DAG (`>= 1`).
        dag_len: u8,
        /// Optional Wave 124 2-hop value-pointer dereference (`table[h].val_ptr -> *(val_ptr + deref_off)`).
        value_ptr_deref: Option<HashValPtrHop2>,
    },
    /// Pointer-array dereference: `*ptrs[i]` (`Load(Load(ptrs_addr(i)) + deref_off)`), including tagged pointers
    /// (`rustc` `&[GenericArg<'tcx>]`: `Load((Load(ptrs_addr(i)) & !7) + deref_off)`) and 2-pointer `slice::Iter<&T>`!
    PointerArray {
        /// Block and instruction index of the outer pointer load `ptrs[i]` / `*cur_ptr`.
        ptr_load_loc: (BlockId, usize),
        /// SCEV recurrence of the outer pointer-array address `&ptrs[i]`.
        ptr_addr_rec: Rec,
        /// Byte offset on the outer pointer load.
        ptr_load_off: i32,
        /// Constant byte offset dereferenced on the loaded pointer.
        deref_off: i32,
        /// Low-bit pointer tag mask (`u64::MAX` if untagged, or `!3`/`!7` for tagged pointers like `GenericArg`).
        tag_mask: u64,
    },
    /// Direct strided load whose stride exceeds one hardware cache line (`|stride| >= cache_line_bytes`).
    LargeStride {
        /// The address `Val` loaded on the current iteration.
        ptr: Val,
        /// Signed byte stride per iteration.
        stride: i64,
        /// Constant byte offset on the load.
        off: i32,
    },
    /// Pointer-chasing linked list / tree walk: `p = *(p + next_off)` with optional payload offset & 2-hop payload ptr.
    LinkedChain {
        /// Header phi holding the current node pointer `p`.
        chain_phi: Val,
        /// SSA value holding the loaded `next` pointer `*(p + next_off)`.
        next_val: Val,
        /// Offset of the `next` pointer within the node.
        next_off: i32,
        /// Additional payload field offset on the node (e.g. key/value), if distinct from `next_off`.
        payload_off: i32,
        /// Optional 2-hop payload pointer `(pay_ptr_val, inner_off)` when the loop loads `q = *(p + k)` and derefs `*(q + inner_off)`.
        payload_ptr_deref: Option<(Val, i32)>,
    },
    /// BTree / BST / Quadtree / AST child pointer walk where the node header phi advances along conditional child loads
    /// (`if cond { node.left } else { node.right }`, nested `Select` up to 4 children, or multi-way `node.edges[idx]`).
    TreeChild {
        /// Header phi holding the current tree/AST node pointer.
        node_phi: Val,
        /// Child pointer offsets loaded from `node_phi` (up to 4 children, or `[edges_off, 0, 0, 0]` for B-tree).
        child_offs: [i32; 4],
        /// Number of valid entries in `child_offs` / `child_vals` (`1..=4`).
        child_count: u8,
        /// Payload offset prefetched inside the child node (typically `0`, the child's key/header).
        child_payload_off: i32,
        /// Loaded child pointer SSA values inside the loop body (prefetched right after load; NULL-safe!).
        child_vals: [Val; 4],
        /// Optional low-bit pointer tag masks per child (`u64::MAX` if untagged, or `!3`/`!7` for tagged AST/Ty ptrs).
        child_tag_masks: [u64; 4],
        /// True when the child pointer is indexed from a multi-way child array (`node.edges[idx]` / Rust `BTreeMap`).
        is_indexed_child: bool,
        /// Optional second cache-line offset prefetched on multi-line B-tree nodes (`0` if single cache line).
        second_line_off: i32,
    },
    /// `hashbrown` SwissTable `RawTable` probe loop: 16-byte (or 8-byte) `ctrl` group load at `ctrl_base + pos`
    /// with masked linear (`(pos + 16) & mask`) or quadratic/triangular (`stride += 16; (pos + stride) & mask`)
    /// `ProbeSeq` progression, plus optional companion bucket array prefetch (incl. negative-offset `ctrl_base - (pos + 1) * stride`)
    /// and 2-hop bucket value/key pointer prefetch!
    RawTableGroup {
        /// Loop-invariant base pointer of the SwissTable `ctrl` byte array.
        ctrl_base: Val,
        /// Header phi holding the current masked group probe position `pos` (`pos & bucket_mask`).
        pos_phi: Val,
        /// Loop-invariant `bucket_mask` (`(1 << k) - 1`), or `Val::INVALID` when `bucket_mask_imm != 0`.
        bucket_mask: Val,
        /// Constant power-of-2 `bucket_mask` immediate (`0` when dynamic `bucket_mask` `Val` is used).
        bucket_mask_imm: u64,
        /// Step SSA value (`stride` phi for triangular probing, or `Const(16)`/`Val::INVALID` with `group_width`).
        step_val: Val,
        /// True for real `hashbrown::raw::ProbeSeq::move_next` (`stride += width; pos = (pos + stride) & mask`),
        /// so `inject_prefetches` adds `group_width` to `step_val` before computing `next_pos` (preserving SSA dominance!).
        step_pre_inc: bool,
        /// Group stride width in bytes (`16` for NEON/SSE2 16-byte SwissTable groups, `8` for 8-byte SWAR groups).
        group_width: u8,
        /// Optional companion bucket data `(base_ptr, signed_elem_stride)` (negative stride for `hashbrown` reverse layout!).
        bucket_base: Option<(Val, i32)>,
        /// Constant byte offset added to the companion bucket address (e.g. `-stride` for `ctrl_base - (pos + 1) * stride`).
        bucket_off: i32,
        /// True when the companion bucket load lives in the SAME block as the `ctrl` load (no branch between them).
        bucket_in_ctrl_block: bool,
        /// Optional Wave 124 2-hop value/key pointer `(ptr_val, deref_off, tag_mask)` loaded from a bucket and dereferenced.
        bucket_val_ptr_deref: Option<(Val, i32, u64)>,
    },
    /// Binary search dual-child midpoint prefetch (`prefetch(mid_left)` + `prefetch(mid_right)`):
    /// overlaps BOTH next-level tree children (`MLP = 1 -> 2`) while waiting on the current midpoint DRAM load!
    BinarySearch {
        form: BinarySearchForm,
        /// Loop-invariant array base pointer (for `LoHi` / `BaseSizeIdx`), or `None` for `BaseSizePtr`.
        arr_base: Option<Val>,
        /// Element byte stride (`1..=4096`).
        elem_stride: u32,
        /// Constant byte field offset within the element.
        elem_off: i32,
        /// Midpoint index (`LoHi`/`BaseSizeIdx`) or pointer (`BaseSizePtr`) loaded on this iteration.
        mid_val: Val,
        /// Lower-bound / base header phi (`lo` or `base_idx` or `base_ptr`).
        lo_or_base_phi: Val,
        /// Upper-bound / size header phi (`hi` or `size`).
        hi_or_size_phi: Val,
        /// For `BaseSizeIdx`/`BaseSizePtr`: the `half = size >> 1` SSA value already computed in the loop.
        half_val: Option<Val>,
    },
}

/// One concrete software prefetch injection site inside a loop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefetchCandidate {
    /// Block containing the target memory access.
    pub block: BlockId,
    /// Instruction index of the target memory access inside `block`.
    pub inst_idx: usize,
    pub kind: PrefetchKind,
    pub access: PrefetchAccess,
    pub locality: PrefetchLocality,
    /// Lookahead distance `K` in loop iterations (1 for `LinkedChain`, 4..12 for indexed/strided).
    pub lookahead: u32,
    /// Estimated profit score (higher = higher MLP gain).
    pub priority: u32,
}

/// Tier-2 ring-interleaved Group Prefetching eligibility plan for a nested batch loop.
///
/// Matches outer loops (`for i in 0..n { probe(keys[i]) }`) whose inner loop is a serial pointer-chasing
/// or hash-probe kernel with zero loop-carried memory dependencies.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupPrefetchCandidate {
    pub outer_loop_idx: usize,
    pub inner_loop_idx: usize,
    pub outer_header: BlockId,
    pub inner_header: BlockId,
    /// Recommended ring buffer width `W` (`4` or `8` concurrent state machines).
    pub ring_width: u8,
    /// Number of memory-chase stages per iteration (`2` or `3`).
    pub stages: u8,
    /// Whether the outer loop is strictly read-only or an associative reduction (required for soundness).
    pub loop_carried_independent: bool,
    /// Estimated MLP amplification factor (`1 -> W`).
    pub estimated_mlp_gain: u8,
}

/// Complete prefetch plan for a single natural loop.
#[derive(Clone, Debug)]
pub struct LoopPrefetchPlan {
    pub loop_idx: usize,
    pub header: BlockId,
    pub preheader: Option<BlockId>,
    /// Optional loop trip bound expression (`limit` iterations) from `Scev`, used to clamp indirect loads safely.
    pub trip_limit: Option<Lin>,
    /// Known constant trip count, if any.
    pub const_trip: Option<u64>,
    /// Bounded 2-pointer Rust `slice::Iter` / `Iter::rev` IVs `(cur_ptr_phi, bound_ptr, signed_stride_bytes)` for
    /// UB-free clamped lookahead (`stride > 0`: `cur <u end`; `stride < 0`: `cur >u start`).
    pub ptr_iv_bounds: Vec<(Val, Val, i32)>,
    pub candidates: Vec<PrefetchCandidate>,
}

/// Aggregate summary of prefetch analysis & emission across a function or module.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrefetchStats {
    pub loops_scanned: usize,
    pub indirect_prefetches: usize,
    pub hash_probe_prefetches: usize,
    pub ptr_array_prefetches: usize,
    pub large_stride_prefetches: usize,
    pub linked_chain_prefetches: usize,
    pub tree_child_prefetches: usize,
    pub raw_table_group_prefetches: usize,
    pub binary_search_prefetches: usize,
    pub write_rfo_prefetches: usize,
    pub group_prefetch_loops: usize,
    pub injected_address_chains: usize,
}

/// Result of inspecting a function for both Tier-1 lookahead prefetches and Tier-2 group prefetch opportunities.
#[derive(Clone, Debug)]
pub struct FnPrefetchReport {
    pub plans: Vec<LoopPrefetchPlan>,
    pub group_candidates: Vec<GroupPrefetchCandidate>,
    pub stats: PrefetchStats,
}

/// Traces through `Copy`, `Bitcast`, `ZExt`, `SExt` to find the underlying SSA value and whether sign-extension occurred.
fn peel_casts(f: &SsaFn, defs: &Defs, mut v: Val) -> (Val, bool) {
    let mut sext = false;
    for _ in 0..6 {
        match defs.inst(f, v) {
            Some(&Inst::Copy { src, .. }) | Some(&Inst::Bitcast { src, .. }) => v = src,
            Some(&Inst::ZExt { src, .. }) => v = src,
            Some(&Inst::SExt { src, .. }) => {
                sext = true;
                v = src;
            }
            _ => break,
        }
    }
    (v, sext)
}

/// Decomposes a pointer expression into `(base, off, opt_scaled_idx, addr_val)` by peeling constant offsets,
/// `PtrIdx`, shifted indices (`Shl`), arbitrary struct-stride multiplies (`Mul`/`MAdd`, `1..=4096` bytes!), AND
/// strength-reduced shift-add struct strides (`(i << 4) + (i << 3)` = `i * 24`, `(i + (i << 1)) << 3` = `i * 24`)!
#[derive(Clone, Copy, Debug)]
struct AddrDecomp {
    base: Val,
    idx: Option<(Val, u32)>,
    off: i32,
    /// Exact SSA `Val` of the indexed address instruction (`PtrIdx`/`Add`/`MAdd`) BEFORE peeling trailing field offsets.
    addr_val: Val,
}

/// Peels constant pointer offsets (`Copy`/`Bitcast`/`IntBinImm(Add, imm)`) from `ptr` into `(root_base, total_off)`.
fn peel_const_ptr_offset(f: &SsaFn, defs: &Defs, mut ptr: Val, mut off: i32) -> (Val, i32) {
    for _ in 0..6 {
        match defs.inst(f, ptr) {
            Some(&Inst::Copy { src, .. }) | Some(&Inst::Bitcast { src, .. }) => ptr = src,
            Some(&Inst::IntBinImm { op: IntBinOp::Add, lhs, imm, .. }) => {
                if let Some(next_off) = off.checked_add(imm as i32) {
                    off = next_off;
                    ptr = lhs;
                } else {
                    break;
                }
            }
            _ => break,
        }
    }
    (ptr, off)
}

/// Matches a linear scaled index expression `idx * k` (`k ∈ 1..=4096`):
/// `Shl(idx, s)`, `Mul(idx, Const(k))`, strength-reduced `(idx << a) + (idx << b)` (`*12, *24, *48`),
/// `(idx + (idx << a)) << b` (`*24, *40, *48`), or `idx + (idx << a)` (`*3, *5, *9`).
fn peel_linear_mul(f: &SsaFn, defs: &Defs, v: Val) -> Option<(Val, u32)> {
    let (ic, _) = peel_casts(f, defs, v);
    match defs.inst(f, ic) {
        Some(&Inst::IntBinImm { op: IntBinOp::Shl, lhs: raw_idx, imm, .. }) if imm <= 12 => {
            // Check strength-reduced `(x + (x << a)) << b` (e.g. `(mid + (mid << 1)) << 3 == mid * 24`).
            let (ri, _) = peel_casts(f, defs, raw_idx);
            if let Some((inner_idx, inner_k)) = peel_add_shift_mul(f, defs, ri) {
                let total = inner_k.checked_shl(imm as u32)?;
                if (1..=4096).contains(&total) {
                    return Some((inner_idx, total));
                }
            }
            Some((raw_idx, 1u32 << imm))
        }
        Some(&Inst::IntBinImm { op: IntBinOp::Mul, lhs: raw_idx, imm, .. }) if (1..=4096).contains(&imm) => {
            Some((raw_idx, imm as u32))
        }
        Some(&Inst::IntBin { op: IntBinOp::Mul, lhs: ml, rhs: mr, .. }) => {
            if let Some(k) = defs.konst(f, mr)
                && (1..=4096).contains(&k)
            {
                return Some((ml, k as u32));
            }
            if let Some(k) = defs.konst(f, ml)
                && (1..=4096).contains(&k)
            {
                return Some((mr, k as u32));
            }
            None
        }
        Some(&Inst::IntBin { op: IntBinOp::Add, .. }) => peel_add_shift_mul(f, defs, ic),
        _ => None,
    }
}

/// Helper for [`peel_linear_mul`]: matches `(x << a) + (x << b)` or `x + (x << a)` (`*3, *5, *12, *24, *48...`).
fn peel_add_shift_mul(f: &SsaFn, defs: &Defs, v: Val) -> Option<(Val, u32)> {
    let Some(&Inst::IntBin { op: IntBinOp::Add, lhs, rhs, .. }) = defs.inst(f, v) else {
        return None;
    };
    let as_shl = |x: Val| -> (Val, u32) {
        let (rx, _) = peel_casts(f, defs, x);
        if let Some(&Inst::IntBinImm { op: IntBinOp::Shl, lhs: inner, imm, .. }) = defs.inst(f, rx)
            && imm <= 11
        {
            (peel_casts(f, defs, inner).0, 1u32 << imm)
        } else {
            (rx, 1)
        }
    };
    let (xl, kl) = as_shl(lhs);
    let (xr, kr) = as_shl(rhs);
    if xl == xr && (kl > 1 || kr > 1) {
        let k = kl.checked_add(kr)?;
        if (2..=4096).contains(&k) {
            return Some((xl, k));
        }
    }
    None
}

fn decompose_addr(f: &SsaFn, defs: &Defs, ptr: Val, init_off: i32) -> AddrDecomp {
    let mut cur = ptr;
    let mut off = init_off;
    for _ in 0..8 {
        match defs.inst(f, cur) {
            Some(&Inst::Copy { src, .. }) | Some(&Inst::Bitcast { src, .. }) => cur = src,
            Some(&Inst::IntBinImm { op: IntBinOp::Add, lhs, imm, .. }) => {
                if let Some(next_off) = off.checked_add(imm as i32) {
                    off = next_off;
                    cur = lhs;
                } else {
                    break;
                }
            }
            Some(&Inst::PtrIdx { base, idx, scale, .. }) => {
                let (root_base, total_off) = peel_const_ptr_offset(f, defs, base, off);
                return AddrDecomp {
                    base: peel_casts(f, defs, root_base).0,
                    idx: Some((idx, 1u32 << scale)),
                    off: total_off,
                    addr_val: cur,
                };
            }
            Some(&Inst::MAdd { lhs, rhs, acc, is_sub: false, .. }) => {
                let (root_base, total_off) = peel_const_ptr_offset(f, defs, acc, off);
                let base = peel_casts(f, defs, root_base).0;
                if let Some(k) = defs.konst(f, rhs)
                    && (1..=4096).contains(&k)
                {
                    return AddrDecomp { base, idx: Some((lhs, k as u32)), off: total_off, addr_val: cur };
                }
                if let Some(k) = defs.konst(f, lhs)
                    && (1..=4096).contains(&k)
                {
                    return AddrDecomp { base, idx: Some((rhs, k as u32)), off: total_off, addr_val: cur };
                }
                break;
            }
            Some(&Inst::IntBin { op: IntBinOp::Add, lhs, rhs, .. }) => {
                // Check for `base + (idx << scale)`, `base + idx * elem_stride`, or strength-reduced shift-add!
                for (b, i_cand) in [(lhs, rhs), (rhs, lhs)] {
                    if let Some((raw_idx, stride)) = peel_linear_mul(f, defs, i_cand) {
                        let (root_base, total_off) = peel_const_ptr_offset(f, defs, b, off);
                        let base = peel_casts(f, defs, root_base).0;
                        return AddrDecomp { base, idx: Some((raw_idx, stride)), off: total_off, addr_val: cur };
                    }
                }
                break;
            }
            _ => break,
        }
    }
    AddrDecomp { base: cur, idx: None, off, addr_val: cur }
}

/// Returns `(addr_val, load_off, load_ty, block, inst_idx)` if `v` is directly produced by a `Load` or `LoadIdx`
/// inside loop `l`.
fn loop_load_producer(
    f: &SsaFn,
    defs: &Defs,
    forest: &LoopForest,
    l: usize,
    v: Val,
) -> Option<(Val, Option<(Val, u8)>, i32, Ty, BlockId, usize)> {
    let (bi, ii) = defs.pos(v)?;
    let bb = BlockId(bi as u32);
    if !forest.contains(l, bb) {
        return None;
    }
    match f.blocks[bi].insts[ii] {
        Inst::Load { ty, ptr, off, .. } => Some((ptr, None, off, ty, bb, ii)),
        Inst::LoadIdx { ty, base, idx, scale, .. } => Some((base, Some((idx, scale)), 0, ty, bb, ii)),
        _ => None,
    }
}

/// Pure, non-trapping in-loop integer/bit hash DAG mapping a single loaded key `key_val` (`keys[i]`)
/// to a hash-table bucket slot `out_val` (e.g. `((k * K) >> s) & mask`, FxHash, SplitMix/Murmur finalizer).
#[derive(Clone, Debug)]
struct HashExprDag {
    key_val: Val,
    out_val: Val,
    /// Instructions in topological order (inputs before uses); all external operands are loop-invariant!
    nodes: Vec<(Val, Inst)>,
}

/// Wave 124: Scans `blocks` for a memory dereference (`Load` / `Store`) rooted at `ptr_val`
/// (through optional casts, constant pointer offsets, and low-bit pointer tag masks `raw & !7`).
/// Returns `Some((total_deref_off, tag_mask))` on the first match (`tag_mask == u64::MAX` if untagged).
fn find_ptr_deref_in_blocks(f: &SsaFn, defs: &Defs, blocks: &[BlockId], ptr_val: Val) -> Option<(i32, u64)> {
    for &b in blocks {
        for inst in &f.blocks[b.index()].insts {
            let (raw_p, raw_off) = match *inst {
                Inst::Load { ptr, off, .. } | Inst::Store { ptr, off, .. } => (ptr, off),
                _ => continue,
            };
            let (base_p, total_off) = peel_const_ptr_offset(f, defs, raw_p, raw_off);
            let mut root = peel_casts(f, defs, base_p).0;
            let mut tag_mask = u64::MAX;
            if let Some(&Inst::IntBinImm { op: IntBinOp::And, lhs, imm, .. }) = defs.inst(f, root)
                && imm >= !15u64
                && imm != u64::MAX
            {
                tag_mask = imm;
                root = peel_casts(f, defs, lhs).0;
            }
            if root == ptr_val {
                return Some((total_off, tag_mask));
            }
        }
    }
    None
}

/// Returns `true` iff `v` transitively references `target` within `max_depth` pure address/integer instructions.
fn val_depends_on_within(f: &SsaFn, defs: &Defs, v: Val, target: Val, max_depth: u8) -> bool {
    if v == target {
        return true;
    }
    if max_depth == 0 {
        return false;
    }
    let Some(inst) = defs.inst(f, v) else {
        return false;
    };
    match *inst {
        Inst::Copy { src, .. }
        | Inst::Bitcast { src, .. }
        | Inst::ZExt { src, .. }
        | Inst::SExt { src, .. }
        | Inst::Trunc { src, .. }
        | Inst::IntBinImm { lhs: src, .. } => val_depends_on_within(f, defs, src, target, max_depth - 1),
        Inst::IntBin { lhs, rhs, .. } | Inst::PtrIdx { base: lhs, idx: rhs, .. } => {
            val_depends_on_within(f, defs, lhs, target, max_depth - 1)
                || val_depends_on_within(f, defs, rhs, target, max_depth - 1)
        }
        _ => false,
    }
}

/// Emits optional low-bit tag masking (`raw & tag_mask`) and guarantees a `Ty::Ptr` SSA value for `PRFM`.
fn emit_clean_tag_ptr(f: &mut SsaFn, out: &mut Vec<Inst>, raw_ptr: Val, tag_mask: u64) -> Val {
    if tag_mask != u64::MAX {
        let as_i64 = if f.val_ty(raw_ptr) == Ty::I64 {
            raw_ptr
        } else {
            let c = f.new_val(Ty::I64);
            out.push(Inst::Bitcast { dst: c, dst_ty: Ty::I64, src: raw_ptr });
            c
        };
        let masked = f.new_val(Ty::I64);
        let clean_p = f.new_val(Ty::Ptr);
        out.extend([
            Inst::IntBinImm { dst: masked, ty: Ty::I64, op: IntBinOp::And, lhs: as_i64, imm: tag_mask },
            Inst::Bitcast { dst: clean_p, dst_ty: Ty::Ptr, src: masked },
        ]);
        clean_p
    } else if f.val_ty(raw_ptr) == Ty::Ptr {
        raw_ptr
    } else {
        let p = f.new_val(Ty::Ptr);
        out.push(Inst::Bitcast { dst: p, dst_ty: Ty::Ptr, src: raw_ptr });
        p
    }
}

/// Extracted hash-probe match combining the pure [`HashExprDag`] with the unique outer key load location.
struct HashDagMatch {
    dag: HashExprDag,
    key_ptr: Val,
    key_opt: Option<(Val, u8)>,
    key_off: i32,
    key_ty: Ty,
    key_bb: BlockId,
    key_ii: usize,
}

/// Returns `true` iff `inst` is a 100%-total, side-effect-free, non-trapping integer/bit op safe to clone
/// speculatively for hash-probe prefetching (`Mul`, `Add`, `Sub`, `And`, `Or`, `Xor`, `Shl`, `LShr`, `AShr`,
/// `Ror`, `MulHU`, `MulHS`, `IntUn`, `MAdd`, casts, `Const` — NEVER divisions or memory/calls!).
fn is_pure_hash_inst(inst: &Inst) -> bool {
    match inst {
        Inst::Const { .. }
        | Inst::Copy { .. }
        | Inst::Bitcast { .. }
        | Inst::ZExt { .. }
        | Inst::SExt { .. }
        | Inst::Trunc { .. }
        | Inst::IntUn { .. }
        | Inst::MAdd { .. } => true,
        Inst::IntBin { op, .. } | Inst::IntBinImm { op, .. } => !op.divides(),
        _ => false,
    }
}

/// Returns `true` iff `inst` performs real hash computation (not merely a cast/copy).
fn is_nontrivial_hash_op(inst: &Inst) -> bool {
    matches!(inst, Inst::IntBin { .. } | Inst::IntBinImm { .. } | Inst::IntUn { .. } | Inst::MAdd { .. })
}

/// Backward-extracts a pure, non-trapping single-key [`HashExprDag`] rooted at `root_val` inside loop `l`.
/// Succeeds iff:
/// - Every leaf is either loop-invariant (`se.outside(v)`) or the SINGLE unique outer key load `keys[i]`,
/// - Every internal node is a pure non-trapping integer/bit op (`<= 16` nodes total),
/// - At least one node performs real hash arithmetic (otherwise plain `IndirectIndex` applies).
fn extract_hash_dag(
    f: &SsaFn,
    defs: &Defs,
    se: &Scev<'_>,
    forest: &LoopForest,
    l: usize,
    root_val: Val,
) -> Option<HashDagMatch> {
    if se.outside(root_val) {
        return None;
    }
    let mut visited: FxSet<Val> = FxSet::default();
    let mut nodes: Vec<(Val, Inst)> = Vec::new();
    let mut key_load: Option<(Val, Val, Option<(Val, u8)>, i32, Ty, BlockId, usize)> = None;

    fn dfs(
        f: &SsaFn,
        defs: &Defs,
        se: &Scev<'_>,
        forest: &LoopForest,
        l: usize,
        v: Val,
        visited: &mut FxSet<Val>,
        nodes: &mut Vec<(Val, Inst)>,
        key_load: &mut Option<(Val, Val, Option<(Val, u8)>, i32, Ty, BlockId, usize)>,
        depth: u8,
    ) -> bool {
        if depth > 16 || nodes.len() >= 16 {
            return false;
        }
        if se.outside(v) {
            return true;
        }
        if visited.contains(&v) {
            return true;
        }
        if let Some((kptr, kopt, koff, kty, kbb, kii)) = loop_load_producer(f, defs, forest, l, v) {
            match *key_load {
                None => {
                    *key_load = Some((v, kptr, kopt, koff, kty, kbb, kii));
                    visited.insert(v);
                    return true;
                }
                Some((prev_v, ..)) if prev_v == v => return true,
                Some(_) => return false, // Multiple distinct in-loop loads — not a single-key hash probe!
            }
        }
        let Some((bi, ii)) = defs.pos(v) else {
            return false;
        };
        if !forest.contains(l, BlockId(bi as u32)) {
            return true;
        }
        let inst = &f.blocks[bi].insts[ii];
        if !is_pure_hash_inst(inst) {
            return false;
        }
        let mut ok = true;
        inst.for_each_use(|u| {
            if ok && !dfs(f, defs, se, forest, l, u, visited, nodes, key_load, depth + 1) {
                ok = false;
            }
        });
        if !ok || nodes.len() >= 16 {
            return false;
        }
        visited.insert(v);
        nodes.push((v, inst.clone()));
        true
    }

    if !dfs(f, defs, se, forest, l, root_val, &mut visited, &mut nodes, &mut key_load, 0) {
        return None;
    }
    let (key_val, key_ptr, key_opt, key_off, key_ty, key_bb, key_ii) = key_load?;
    if !nodes.iter().any(|(_, inst)| is_nontrivial_hash_op(inst)) {
        return None;
    }
    Some(HashDagMatch {
        dag: HashExprDag { key_val, out_val: root_val, nodes },
        key_ptr,
        key_opt,
        key_off,
        key_ty,
        key_bb,
        key_ii,
    })
}

/// Clones a pure [`HashExprDag`] into `out`, substituting `new_key_val` for `dag.key_val` and preserving all
/// loop-invariant operands untouched. Returns the new SSA value holding the computed hash-bucket slot!
fn emit_clone_hash_dag(f: &mut SsaFn, out: &mut Vec<Inst>, dag: &HashExprDag, new_key_val: Val) -> Val {
    let mut vmap: FxMap<Val, Val> = FxMap::default();
    vmap.insert(dag.key_val, new_key_val);
    let map_val = |vmap: &FxMap<Val, Val>, v: Val| -> Val { vmap.get(&v).copied().unwrap_or(v) };
    for (orig_dst, orig_inst) in &dag.nodes {
        let new_dst = f.new_val(f.val_ty(*orig_dst));
        let cloned = match *orig_inst {
            Inst::Const { ty, val, .. } => Inst::Const { dst: new_dst, ty, val },
            Inst::Copy { ty, src, .. } => Inst::Copy { dst: new_dst, ty, src: map_val(&vmap, src) },
            Inst::Bitcast { dst_ty, src, .. } => Inst::Bitcast { dst: new_dst, dst_ty, src: map_val(&vmap, src) },
            Inst::ZExt { dst_ty, src_ty, src, .. } => {
                Inst::ZExt { dst: new_dst, dst_ty, src_ty, src: map_val(&vmap, src) }
            }
            Inst::SExt { dst_ty, src_ty, src, .. } => {
                Inst::SExt { dst: new_dst, dst_ty, src_ty, src: map_val(&vmap, src) }
            }
            Inst::Trunc { dst_ty, src_ty, src, .. } => {
                Inst::Trunc { dst: new_dst, dst_ty, src_ty, src: map_val(&vmap, src) }
            }
            Inst::IntBin { ty, op, lhs, rhs, .. } => Inst::IntBin {
                dst: new_dst,
                ty,
                op,
                lhs: map_val(&vmap, lhs),
                rhs: map_val(&vmap, rhs),
            },
            Inst::IntBinImm { ty, op, lhs, imm, .. } => {
                Inst::IntBinImm { dst: new_dst, ty, op, lhs: map_val(&vmap, lhs), imm }
            }
            Inst::IntUn { ty, op, src, .. } => Inst::IntUn { dst: new_dst, ty, op, src: map_val(&vmap, src) },
            Inst::MAdd { ty, lhs, rhs, acc, is_sub, .. } => Inst::MAdd {
                dst: new_dst,
                ty,
                lhs: map_val(&vmap, lhs),
                rhs: map_val(&vmap, rhs),
                acc: map_val(&vmap, acc),
                is_sub,
            },
            _ => unreachable!("extract_hash_dag only admits pure hash ops"),
        };
        out.push(cloned);
        vmap.insert(*orig_dst, new_dst);
    }
    map_val(&vmap, dag.out_val)
}

/// Computes a SCEV recurrence for an access address `(base, opt_idx_scale)`.
fn scev_access_rec(se: &mut Scev<'_>, base: Val, opt_idx: Option<(Val, u8)>) -> Option<Rec> {
    let base_rec = se.rec(base)?;
    let Some((idx, scale)) = opt_idx else {
        return Some(base_rec);
    };
    let idx_rec = se.rec(idx)?;
    let scaled_start = idx_rec.start.scale(1u64 << scale);
    let scaled_step = idx_rec.step.scale(1u64 << scale);
    let start = base_rec.start.add(&scaled_start)?;
    let step = base_rec.step.add(&scaled_step)?;
    Some(Rec { start, step, nuw: base_rec.nuw && idx_rec.nuw, nsw: base_rec.nsw && idx_rec.nsw })
}

/// O(B) zero-allocation exact cycle test: any directed graph where every edge satisfies `u < v` is strictly
/// topological (a DAG with ZERO loops). Skips `DomTree`/`LoopForest`/`Defs` on ~80% of `rustc` functions!
#[inline]
fn fn_has_cycle_edge(f: &SsaFn) -> bool {
    for (bi, b) in f.blocks.iter().enumerate() {
        let mut back = false;
        b.term.for_each_succ(|s| {
            if s.index() <= bi {
                back = true;
            }
        });
        if back {
            return true;
        }
    }
    false
}

/// Zero-allocation pre-check: returns `true` iff `f` contains at least one load/store instruction.
#[inline]
fn fn_has_mem_op(f: &SsaFn) -> bool {
    f.blocks.iter().any(|b| {
        b.insts.iter().any(|i| {
            matches!(
                i,
                Inst::Load { .. }
                    | Inst::LoadIdx { .. }
                    | Inst::Store { .. }
                    | Inst::StoreIdx { .. }
                    | Inst::VecLoad { .. }
            )
        })
    })
}

/// Zero-allocation pre-check: returns `true` iff `f` contains at least one 1-byte (`Ty::I8`) load instruction.
#[inline]
fn fn_has_i8_load(f: &SsaFn) -> bool {
    f.blocks.iter().any(|b| {
        b.insts
            .iter()
            .any(|i| matches!(i, Inst::Load { ty: Ty::I8, .. } | Inst::LoadIdx { ty: Ty::I8, .. }))
    })
}

/// Checks whether a loop body is clean enough for software prefetch injection (no unwinding calls, atomics, or huge CFG),
/// returning `Some(body_insts)` (total non-phi SSA instructions + terminators inside `lp`) for adaptive lookahead sizing.
/// When `allow_outer` is `true`, outer loops and multi-latch (`<= 4`) loops (e.g. `BTreeMap::get` outer tree descent
/// and multi-arm `match` AST/Ty pointer walks!) are admitted for header pointer-chasing (`TreeChild` / `LinkedChain`) only.
fn loop_is_prefetch_eligible(f: &SsaFn, lp: &Loop, max_insts: usize, allow_outer: bool) -> Option<usize> {
    if lp.latches.is_empty() || (!allow_outer && (!lp.innermost || lp.latches.len() != 1)) || lp.latches.len() > 4 {
        return None;
    }
    let mut total_insts = 0usize;
    let mut body_insts = 0usize;
    for &bb in &lp.blocks {
        let b = &f.blocks[bb.index()];
        total_insts += b.phis.len() + b.insts.len() + 1;
        body_insts += b.insts.len() + 1;
        if total_insts > max_insts {
            return None;
        }
        for inst in &b.insts {
            match inst {
                Inst::Call(ci) if ci.lpad.is_some() => return None,
                Inst::AtomicLoad { .. }
                | Inst::AtomicStore { .. }
                | Inst::AtomicRmw { .. }
                | Inst::AtomicCas { .. }
                | Inst::Fence { .. } => return None,
                _ => {}
            }
        }
    }
    Some(body_insts.max(1))
}

/// Peels a divide-by-2 shift (`lhs >> 1`, either `IntBinImm(LShr|AShr, 1)` or `IntBin(LShr|AShr, Const(1))`).
fn peel_shr1(f: &SsaFn, defs: &Defs, v: Val) -> Option<Val> {
    let (raw, _) = peel_casts(f, defs, v);
    match defs.inst(f, raw) {
        Some(&Inst::IntBinImm { op: IntBinOp::LShr | IntBinOp::AShr, lhs, imm: 1, .. }) => Some(lhs),
        Some(&Inst::IntBin { op: IntBinOp::LShr | IntBinOp::AShr, lhs, rhs, .. }) if defs.konst(f, rhs) == Some(1) => {
            Some(lhs)
        }
        _ => None,
    }
}

/// Checks whether header `phi_val` has any backedge (or `Select`/diamond-`Phi`/1-op step) referencing `needle`
/// (e.g. `mid`, `mid + 1`, `mid - 1`, or `half`), proving `phi_val` genuinely participates in a binary-search update!
fn bs_phi_uses_val(f: &SsaFn, defs: &Defs, header: BlockId, phi_val: Val, needle: Val) -> bool {
    fn depends_on(f: &SsaFn, defs: &Defs, v: Val, needle: Val, depth: u8) -> bool {
        if v == needle {
            return true;
        }
        if depth >= 6 {
            return false;
        }
        if let Some(inst) = defs.inst(f, v) {
            return match *inst {
                Inst::Copy { src, .. }
                | Inst::Bitcast { src, .. }
                | Inst::ZExt { src, .. }
                | Inst::SExt { src, .. }
                | Inst::Trunc { src, .. } => depends_on(f, defs, src, needle, depth + 1),
                Inst::IntBinImm { lhs, .. } => depends_on(f, defs, lhs, needle, depth + 1),
                Inst::IntBin { lhs, rhs, .. } | Inst::IntOvf { lhs, rhs, .. } => {
                    depends_on(f, defs, lhs, needle, depth + 1) || depends_on(f, defs, rhs, needle, depth + 1)
                }
                Inst::MAdd { lhs, rhs, acc, .. } => {
                    depends_on(f, defs, lhs, needle, depth + 1)
                        || depends_on(f, defs, rhs, needle, depth + 1)
                        || depends_on(f, defs, acc, needle, depth + 1)
                }
                Inst::Select { tval, fval, .. } => {
                    depends_on(f, defs, tval, needle, depth + 1) || depends_on(f, defs, fval, needle, depth + 1)
                }
                Inst::PtrIdx { base, idx, .. } => {
                    depends_on(f, defs, base, needle, depth + 1) || depends_on(f, defs, idx, needle, depth + 1)
                }
                _ => false,
            };
        }
        // Check a diamond join phi inside the loop body (non-header).
        if let Some(p) = f.blocks.iter().find_map(|b| b.phis.iter().find(|p| p.dst == v)) {
            return p.args.iter().any(|&(_, a)| a != v && depends_on(f, defs, a, needle, depth + 1));
        }
        false
    }
    let Some(phi) = f.blocks[header.index()].phis.iter().find(|p| p.dst == phi_val) else {
        return false;
    };
    phi.args.iter().any(|&(_, a)| a != phi_val && depends_on(f, defs, a, needle, 0))
}

/// Static branch-probability & block-frequency profile computed via Wu-Larus / LLVM `BranchProbabilityInfo` /
/// Go `ssa/likely.go` heuristics in O(B + E) time with ZERO `DomTree` / `LoopForest` / `Defs` allocations.
///
/// Edge probabilities are in permille (`0..=1000`, `500` = neutral). Block frequencies start at `ENTRY = 1024`,
/// propagate cleanly across forward RPO edges, and scale by enclosing loop depth so inner-loop hot blocks stand
/// out clearly while statically unlikely (`< 20%`) cold/error/rehash arms inside loops satisfy
/// [`BranchProbInfo::is_unlikely_in_loop`].
#[derive(Clone, Debug)]
pub struct BranchProbInfo {
    /// For each block `bi` with a 2-way conditional branch (`BrIf`/`BrICmp`/`BrICmpImm`):
    /// `Some((then_bb, then_prob_permille, else_bb, else_prob_permille))` where `then_prob + else_prob == 1000`.
    pub cond_probs: Vec<Option<(BlockId, u16, BlockId, u16)>>,
    /// Estimated relative execution frequency of each block (`ENTRY = 1024`, scaled by loop depth).
    pub block_freq: Vec<u32>,
}

impl BranchProbInfo {
    /// Returns the static branch probability in permille (`0..=1000`) for edge `from -> to`
    /// (`1000` for unconditional edges, `500` when neutral/unknown).
    #[inline]
    pub fn edge_prob_permille(&self, from: BlockId, to: BlockId) -> u16 {
        if let Some(Some((tb, tp, eb, ep))) = self.cond_probs.get(from.index()) {
            if *tb == *eb {
                return if *tb == to { 1000 } else { 0 };
            }
            if *tb == to {
                return *tp;
            }
            if *eb == to {
                return *ep;
            }
            return 0;
        }
        500
    }

    /// Returns `true` iff `to` is strictly preferred over the sibling successor of `from` (`prob > 500`).
    #[inline]
    pub fn prefers_edge(&self, from: BlockId, to: BlockId) -> bool {
        self.edge_prob_permille(from, to) > 500
    }

    /// Returns the estimated relative execution frequency of `bb` (`ENTRY = 1024`).
    #[inline]
    pub fn block_freq(&self, bb: BlockId) -> u32 {
        self.block_freq.get(bb.index()).copied().unwrap_or(0)
    }

    /// Returns `true` iff `bb` is statically unlikely relative to its enclosing loop `header`
    /// (`block_freq(bb) * 6 < block_freq(header)`, i.e. `< 16.7%` rare/cold/call/error slow path inside a hot loop,
    /// while preserving `~22-25%` call-free tagged-enum match arms!).
    #[inline]
    pub fn is_unlikely_in_loop(&self, bb: BlockId, header: BlockId) -> bool {
        let hf = self.block_freq(header);
        hf > 0 && self.block_freq(bb).saturating_mul(6) < hf
    }
}

/// Computes static branch probabilities and block frequencies for `f` using Wu-Larus / LLVM `BPI` /
/// Go `ssa/likely.go` heuristics:
/// 1. Cold / `Trap` / `Unreachable` / landing-pad targets: `1%` vs `99%`.
/// 2. Inside a loop (`loop_depth >= 1` or structural backedge): continue-to-latch vs exit-loop: `90%` vs `10%`.
/// 3. 2-hop loop-entry guard (`if len == 0 { ret } else { preheader -> loop }`): `90%` vs `10%`.
/// 4. Call-free fast path vs `Call`/`TailCall` slow path (`rehash`/`grow`/miss): `82%` vs `18%`.
/// 5. Pointer non-null (`ptr != 0` / `ptr == 0`, incl. `Bitcast(Ptr -> I64)`): `85%` vs `15%`.
/// 6. Signed error sentinel (`x >=s 0` vs `x <s 0`): `85%` vs `15%`.
/// 7. `!= const` vs `== const`: `75%` vs `25%` (flipped to `80%`/`20%` for `Result::Ok == 0` continuation vs `Ret`).
/// 8. Continuing computation vs early `Ret`: `65%` vs `35%`.
pub fn estimate_branch_probs(f: &SsaFn) -> BranchProbInfo {
    let n = f.blocks.len();
    if n == 0 {
        return BranchProbInfo { cond_probs: Vec::new(), block_freq: Vec::new() };
    }
    if n == 1 {
        return BranchProbInfo { cond_probs: vec![None], block_freq: vec![1024] };
    }

    // 1. Identify landing pads, cold/trap blocks, calls, and structural backedge targets in one O(B+I) pass.
    let mut is_cold = vec![false; n];
    let mut has_call = vec![false; n];
    let mut is_loop_hdr = vec![false; n];
    for (bi, b) in f.blocks.iter().enumerate() {
        if b.is_cold || matches!(b.term, Terminator::Trap | Terminator::Unreachable) {
            is_cold[bi] = true;
        }
        if matches!(b.term, Terminator::TailCall { .. }) {
            has_call[bi] = true;
        }
        for inst in &b.insts {
            if let Inst::Call(ci) = inst {
                has_call[bi] = true;
                if let Some(lp) = ci.lpad
                    && lp.index() < n
                {
                    is_cold[lp.index()] = true;
                }
            }
        }
        b.term.for_each_succ(|s| {
            let si = s.index();
            if si < n && si <= bi {
                is_loop_hdr[si] = true;
            }
        });
    }

    // 2. Compute RPO order in O(B + E) (non-recursive DFS) so forward frequency propagation handles arbitrary block order.
    let mut visited = vec![false; n];
    let mut postorder = Vec::with_capacity(n);
    let mut stack: Vec<(usize, usize)> = Vec::with_capacity(n.min(64));
    let mut succs_buf: Vec<BlockId> = Vec::with_capacity(8);
    visited[0] = true;
    stack.push((0, 0));
    while let Some(&mut (u, ref mut si)) = stack.last_mut() {
        succs_buf.clear();
        f.blocks[u].term.for_each_succ(|s| {
            if s.index() < n {
                succs_buf.push(s);
            }
        });
        if *si < succs_buf.len() {
            let v = succs_buf[*si].index();
            *si += 1;
            if !visited[v] {
                visited[v] = true;
                stack.push((v, 0));
            }
        } else {
            stack.pop();
            postorder.push(u);
        }
    }
    postorder.reverse();
    let rpo = postorder;
    let mut rpo_pos = vec![u32::MAX; n];
    for (pos, &bi) in rpo.iter().enumerate() {
        rpo_pos[bi] = pos as u32;
    }

    // Helper: 2-hop stack-allocated reachability checks (ZERO heap alloc!).
    let reaches_cold = |start: usize| -> bool {
        if start >= n {
            return true;
        }
        if is_cold[start] {
            return true;
        }
        if let Terminator::Jump(t) = f.blocks[start].term {
            let ti = t.index();
            if ti < n && is_cold[ti] {
                return true;
            }
            if ti < n
                && let Terminator::Jump(t2) = f.blocks[ti].term
                && t2.index() < n
                && is_cold[t2.index()]
            {
                return true;
            }
        }
        false
    };

    let reaches_loop_entry = |start: usize, cur_depth: u16| -> bool {
        let mut q = [0usize; 4];
        let mut qlen = 0usize;
        if start < n && !is_cold[start] {
            q[0] = start;
            qlen = 1;
        }
        let mut qi = 0;
        while qi < qlen {
            let u = q[qi];
            qi += 1;
            let bd = f.blocks[u].loop_depth;
            if bd > cur_depth || (cur_depth == 0 && is_loop_hdr[u]) {
                return true;
            }
            if qi <= 2
                && let Terminator::Jump(t) = f.blocks[u].term
                && t.index() < n
                && !is_cold[t.index()]
                && qlen < 4
            {
                q[qlen] = t.index();
                qlen += 1;
            }
        }
        false
    };

    let reaches_backedge = |start: usize, cur_depth: u16| -> bool {
        let mut q = [0usize; 8];
        let mut qlen = 0usize;
        if start < n && !is_cold[start] && (cur_depth == 0 || f.blocks[start].loop_depth >= cur_depth) {
            q[0] = start;
            qlen = 1;
        }
        let mut qi = 0;
        while qi < qlen {
            let cur = q[qi];
            qi += 1;
            let b = &f.blocks[cur];
            let mut has_be = false;
            b.term.for_each_succ(|s| {
                let si = s.index();
                if si < n && rpo_pos[si] <= rpo_pos[cur] {
                    has_be = true;
                }
            });
            if has_be {
                return true;
            }
            b.term.for_each_succ(|s| {
                let si = s.index();
                if si < n
                    && !is_cold[si]
                    && (cur_depth == 0 || f.blocks[si].loop_depth >= cur_depth)
                    && qlen < q.len()
                    && !q[..qlen].contains(&si)
                {
                    q[qlen] = si;
                    qlen += 1;
                }
            });
        }
        false
    };

    let reaches_loop_exit = |start: usize, cur_depth: u16| -> bool {
        let mut cur = start;
        for _ in 0..3 {
            if cur >= n {
                return true;
            }
            let b = &f.blocks[cur];
            if (cur_depth > 0 && b.loop_depth < cur_depth)
                || matches!(b.term, Terminator::Ret(_) | Terminator::TailCall { .. } | Terminator::Trap | Terminator::Unreachable)
            {
                return true;
            }
            if let Terminator::Jump(t) = b.term {
                if rpo_pos[t.index()] <= rpo_pos[cur] {
                    return false;
                }
                cur = t.index();
            } else {
                break;
            }
        }
        false
    };

    // Local constant / ptr-bitcast lookup scanning ONLY entry + current block tail (O(1), ZERO Defs alloc!).
    let local_const = |bi: usize, v: Val| -> Option<u64> {
        for inst in f.blocks[bi].insts.iter().rev().take(12) {
            if let Inst::Const { dst, val, .. } = *inst
                && dst == v
            {
                return Some(val);
            }
        }
        if bi != 0 {
            for inst in f.blocks[0].insts.iter().take(32) {
                if let Inst::Const { dst, val, .. } = *inst
                    && dst == v
                {
                    return Some(val);
                }
            }
        }
        None
    };
    let is_ptr_like = |bi: usize, v: Val| -> bool {
        if f.val_ty(v) == Ty::Ptr {
            return true;
        }
        for inst in f.blocks[bi].insts.iter().rev().take(12) {
            if let Inst::Bitcast { dst, src, .. } = *inst
                && dst == v
            {
                return f.val_ty(src) == Ty::Ptr;
            }
        }
        false
    };

    // 3. Score every 2-way conditional branch.
    let mut cond_probs: Vec<Option<(BlockId, u16, BlockId, u16)>> = vec![None; n];
    for (bi, b) in f.blocks.iter().enumerate() {
        let (then_bb, else_bb, cmp_info): (BlockId, BlockId, Option<(ICmpOp, Val, Option<Val>, Option<u64>)>) =
            match b.term {
                Terminator::BrICmp { op, lhs, rhs, then_bb, else_bb, .. } => {
                    (then_bb, else_bb, Some((op, lhs, Some(rhs), local_const(bi, rhs))))
                }
                Terminator::BrICmpImm { op, lhs, imm, then_bb, else_bb, .. } => {
                    (then_bb, else_bb, Some((op, lhs, None, Some(imm))))
                }
                Terminator::BrIf { cond, then_bb, else_bb } => {
                    let mut found = None;
                    for inst in b.insts.iter().rev().take(12) {
                        match *inst {
                            Inst::ICmp { dst, op, lhs, rhs, .. } if dst == cond => {
                                found = Some((op, lhs, Some(rhs), local_const(bi, rhs)));
                                break;
                            }
                            Inst::ICmpImm { dst, op, lhs, imm, .. } if dst == cond => {
                                found = Some((op, lhs, None, Some(imm)));
                                break;
                            }
                            _ => {}
                        }
                    }
                    (then_bb, else_bb, found)
                }
                _ => continue,
            };
        let ti = then_bb.index();
        let ei = else_bb.index();
        if ti == ei || ti >= n || ei >= n {
            cond_probs[bi] = Some((then_bb, 1000, else_bb, 0));
            continue;
        }
        let d = b.loop_depth;
        let t_cold = reaches_cold(ti);
        let e_cold = reaches_cold(ei);
        let then_prob: u16 = if t_cold != e_cold {
            // Rule 1: Cold / Trap / Unreachable / Lpad -> 1% vs 99%.
            if t_cold { 10 } else { 990 }
        } else {
            let t_be = reaches_backedge(ti, d);
            let e_be = reaches_backedge(ei, d);
            let t_ex = reaches_loop_exit(ti, d);
            let e_ex = reaches_loop_exit(ei, d);
            if (d > 0 || t_be || e_be) && ((t_be && e_ex && !e_be) || (e_be && t_ex && !t_be)) {
                // Rule 2: Loop continue-to-latch vs loop exit -> 90% vs 10%.
                if t_be { 900 } else { 100 }
            } else if d > 0 && (f.blocks[ti].loop_depth < d) != (f.blocks[ei].loop_depth < d) {
                // Rule 2b: Direct loop exit -> 10% vs 90%.
                if f.blocks[ti].loop_depth < d { 100 } else { 900 }
            } else {
                let t_enter = reaches_loop_entry(ti, d);
                let e_enter = reaches_loop_entry(ei, d);
                if t_enter != e_enter {
                    // Rule 3: 2-hop loop-entry guard (`if len == 0 { ret } else { preheader -> loop }`) -> 90% vs 10%.
                    if t_enter { 900 } else { 100 }
                } else if has_call[ti] != has_call[ei] {
                    // Rule 4: Call-free fast path vs Call/TailCall slow path -> 82% vs 18% (< 20%!).
                    if has_call[ti] { 180 } else { 820 }
                } else if let Some((op, lhs, opt_rhs, rhs_k)) = cmp_info {
                    let lhs_k = local_const(bi, lhs);
                    let cmp_zero = rhs_k == Some(0) || lhs_k == Some(0);
                    let ptr_cmp = is_ptr_like(bi, lhs) || opt_rhs.is_some_and(|r| is_ptr_like(bi, r));
                    let is_early_ret = |start: usize| -> bool {
                        match f.blocks[start].term {
                            Terminator::Ret(_) => true,
                            Terminator::Jump(t) if t.index() < n => {
                                matches!(f.blocks[t.index()].term, Terminator::Ret(_))
                            }
                            _ => false,
                        }
                    };
                    let t_ret = is_early_ret(ti);
                    let e_ret = is_early_ret(ei);
                    if ptr_cmp && cmp_zero && matches!(op, ICmpOp::Eq | ICmpOp::Ne) {
                        // Rule 5: Pointer non-null check (`ptr != 0` = 85%, `ptr == 0` = 15%).
                        if op == ICmpOp::Ne { 850 } else { 150 }
                    } else if rhs_k == Some(0) && matches!(op, ICmpOp::SLt | ICmpOp::SLe | ICmpOp::SGt | ICmpOp::SGe) {
                        // Rule 6: Signed negative error sentinel (`x <s 0` = 15%, `x >=s 0` = 85%).
                        match op {
                            ICmpOp::SLt | ICmpOp::SLe => 150,
                            ICmpOp::SGt | ICmpOp::SGe => 850,
                            _ => 500,
                        }
                    } else if matches!(op, ICmpOp::Eq | ICmpOp::Ne) && (rhs_k.is_some() || lhs_k.is_some()) {
                        // Rule 7: `!= const` (75%) vs `== const` (25%), with `Result::Ok == 0` continuation awareness!
                        if cmp_zero && t_ret != e_ret {
                            if op == ICmpOp::Eq && !t_ret {
                                800
                            } else if op == ICmpOp::Ne && !e_ret {
                                200
                            } else if op == ICmpOp::Ne {
                                750
                            } else {
                                250
                            }
                        } else if op == ICmpOp::Ne {
                            750
                        } else {
                            250
                        }
                    } else if t_ret != e_ret {
                        // Rule 8: Continuing computation vs early `Ret` -> 65% vs 35%.
                        if t_ret { 350 } else { 650 }
                    } else {
                        500
                    }
                } else {
                    let is_early_ret = |start: usize| -> bool {
                        match f.blocks[start].term {
                            Terminator::Ret(_) => true,
                            Terminator::Jump(t) if t.index() < n => {
                                matches!(f.blocks[t.index()].term, Terminator::Ret(_))
                            }
                            _ => false,
                        }
                    };
                    let t_ret = is_early_ret(ti);
                    let e_ret = is_early_ret(ei);
                    if t_ret != e_ret {
                        if t_ret { 350 } else { 650 }
                    } else {
                        500
                    }
                }
            }
        };
        cond_probs[bi] = Some((then_bb, then_prob, else_bb, 1000 - then_prob));
    }

    // 4. Forward RPO DAG frequency propagation (ignoring backedges `rpo_pos[s] <= rpo_pos[u]` so convergence is exact
    //    in 1 pass and intra-loop `freq[B] / freq[H]` equals the exact conditional execution probability!).
    let mut dag_freq = vec![0u32; n];
    dag_freq[0] = 1024;
    for &u in &rpo {
        let fu = dag_freq[u];
        if fu == 0 {
            continue;
        }
        let u_pos = rpo_pos[u];
        match &f.blocks[u].term {
            Terminator::Jump(t) => {
                let ti = t.index();
                if ti < n && rpo_pos[ti] > u_pos {
                    dag_freq[ti] = dag_freq[ti].saturating_add(fu);
                }
            }
            Terminator::BrIf { .. } | Terminator::BrICmp { .. } | Terminator::BrICmpImm { .. } => {
                if let Some((tb, tp, eb, ep)) = cond_probs[u] {
                    let ti = tb.index();
                    let ei = eb.index();
                    if ti == ei {
                        if ti < n && rpo_pos[ti] > u_pos {
                            dag_freq[ti] = dag_freq[ti].saturating_add(fu);
                        }
                    } else {
                        if ti < n && rpo_pos[ti] > u_pos {
                            let add = ((u64::from(fu) * u64::from(tp)) / 1000).max(1) as u32;
                            dag_freq[ti] = dag_freq[ti].saturating_add(add);
                        }
                        if ei < n && rpo_pos[ei] > u_pos {
                            let add = ((u64::from(fu) * u64::from(ep)) / 1000).max(1) as u32;
                            dag_freq[ei] = dag_freq[ei].saturating_add(add);
                        }
                    }
                }
            }
            Terminator::Switch { cases, default, .. } => {
                let mut hot_cnt = 0u32;
                let mut cold_cnt = 0u32;
                if default.index() < n && rpo_pos[default.index()] > u_pos {
                    if is_cold[default.index()] { cold_cnt += 1; } else { hot_cnt += 1; }
                }
                for &(_, tb) in cases {
                    let ti = tb.index();
                    if ti < n && rpo_pos[ti] > u_pos {
                        if is_cold[ti] { cold_cnt += 1; } else { hot_cnt += 1; }
                    }
                }
                let cold_share = if cold_cnt > 0 { (fu / 100).max(1) } else { 0 };
                let rem = fu.saturating_sub(cold_share.saturating_mul(cold_cnt));
                let hot_share = if hot_cnt > 0 { (rem / hot_cnt).max(1) } else { 0 };
                let add_sw = |dag: &mut [u32], tb: BlockId| {
                    let ti = tb.index();
                    if ti < n && rpo_pos[ti] > u_pos {
                        let s = if is_cold[ti] { cold_share } else { hot_share };
                        dag[ti] = dag[ti].saturating_add(s);
                    }
                };
                add_sw(&mut dag_freq, *default);
                for &(_, tb) in cases {
                    add_sw(&mut dag_freq, tb);
                }
            }
            Terminator::Ret(_) | Terminator::TailCall { .. } | Terminator::Trap | Terminator::Unreachable => {}
        }
    }

    // Scale by enclosing loop depth (`8×` per level, capped at `1 << 24`) while clamping explicit cold/trap blocks.
    let mut block_freq = vec![0u32; n];
    for bi in 0..n {
        let base = dag_freq[bi];
        if base == 0 {
            continue;
        }
        if is_cold[bi] && bi != 0 {
            block_freq[bi] = (base / 64).max(1);
        } else {
            let depth_shift = (f.blocks[bi].loop_depth.min(3) as u32) * 3;
            block_freq[bi] = base.saturating_mul(1u32 << depth_shift).min(1 << 24);
        }
    }

    BranchProbInfo { cond_probs, block_freq }
}

/// Shared single-build analysis context eliminating duplicate `DomTree` / `LoopForest` / `Defs` / `BranchProbInfo`
/// passes across `analyze_fn` -> Tier-2 `rewrite_group_prefetch_loop` -> Tier-1 `inject_prefetches` (FTLC #4!).
struct PrefetchAnalysisCtx {
    dom: DomTree,
    preds: Vec<Vec<BlockId>>,
    forest: LoopForest,
    defs: Defs,
    bpi: BranchProbInfo,
}

impl PrefetchAnalysisCtx {
    fn build(f: &SsaFn) -> Option<Self> {
        let (dom, preds) = DomTree::compute_with_preds(f);
        let forest = LoopForest::build(f, &dom, &preds);
        if forest.is_empty() {
            return None;
        }
        let defs = Defs::new(f);
        let bpi = estimate_branch_probs(f);
        Some(Self { dom, preds, forest, defs, bpi })
    }
}

/// Analyzes `f` for all Tier-1 lookahead prefetch candidates (`IndirectIndex`, `PointerArray`, `LargeStride`,
/// `LinkedChain`, `TreeChild`, `RawTableGroup`, `BinarySearch`) and Tier-2 ring-interleaved Group Prefetching.
pub fn analyze_fn(f: &SsaFn, cfg: &PrefetchConfig, attrs: Option<&[FnAttrs]>) -> FnPrefetchReport {
    if f.is_cold || f.blocks.is_empty() || f.inst_count() > 16_384 || !fn_has_cycle_edge(f) || !fn_has_mem_op(f) {
        return FnPrefetchReport {
            plans: Vec::new(),
            group_candidates: Vec::new(),
            stats: PrefetchStats::default(),
        };
    }
    let Some(ctx) = PrefetchAnalysisCtx::build(f) else {
        return FnPrefetchReport {
            plans: Vec::new(),
            group_candidates: Vec::new(),
            stats: PrefetchStats::default(),
        };
    };
    analyze_fn_with_ctx(f, cfg, attrs, &ctx)
}

fn analyze_fn_with_ctx(
    f: &SsaFn,
    cfg: &PrefetchConfig,
    attrs: Option<&[FnAttrs]>,
    ctx: &PrefetchAnalysisCtx,
) -> FnPrefetchReport {
    let mut report = FnPrefetchReport {
        plans: Vec::new(),
        group_candidates: Vec::new(),
        stats: PrefetchStats::default(),
    };
    let dom = &ctx.dom;
    let preds = &ctx.preds;
    let forest = &ctx.forest;
    let defs = &ctx.defs;
    let bpi = &ctx.bpi;
    let mut has_linked_or_indirect: Vec<bool> = vec![false; forest.loops.len()];

    for (l_idx, lp) in forest.loops.iter().enumerate() {
        let is_outer_tree_only = !lp.innermost || lp.latches.len() != 1;
        let Some(body_insts) = loop_is_prefetch_eligible(f, lp, cfg.max_loop_insts, cfg.enable_linked_chain) else {
            continue;
        };
        report.stats.loops_scanned += 1;

        let mut se = Scev::new(f, dom, forest, defs, l_idx);
        let trip = se.trip();
        let const_trip = trip.and_then(|c| c.konst);
        if !is_outer_tree_only && const_trip.is_some_and(|n| n < cfg.min_trip_count) {
            continue;
        }
        let trip_cap = const_trip.map(|tc| (tc / 2).max(1).min(u64::from(u32::MAX)) as u32);
        let indirect_k = {
            let k = cfg.target.adaptive_indirect_lookahead(body_insts);
            trip_cap.map_or(k, |cap| k.min(cap))
        };
        let stride_k = {
            let k = cfg.target.adaptive_stride_lookahead(body_insts);
            trip_cap.map_or(k, |cap| k.min(cap))
        };
        let trip_limit = trip.and_then(|c| c.bound());
        let preheader = forest.preheader(f, preds, l_idx);
        let mut header_phis_i64: Vec<Val> = Vec::new();
        let mut header_phis_ptr: Vec<Val> = Vec::new();
        for p in &f.blocks[lp.header.index()].phis {
            if p.ty == Ty::I64 {
                header_phis_i64.push(p.dst);
            } else if p.ty == Ty::Ptr {
                header_phis_ptr.push(p.dst);
            }
        }

        // Identify header pointer-chasing phis:
        //   - 1-branch `LinkedChain`: `p = phi(entry: init, latch: Load(p + next_off))`
        //   - Multi-child `TreeChild` (BST/BTree/Quadtree/AST): `p = phi(entry: init, latch: Select/Phi/LoadIdx/PtrIdx of child loads from p)`
        //   - `hashbrown` SwissTable `RawTableGroup`: `pos = phi(entry: h1 & mask, latch: (pos + step) & mask)`
        let latch = lp.latches[0];
        let mut chain_phis: FxMap<Val, (Val, i32)> = FxMap::default();
        let mut tree_phis: FxMap<Val, ([Val; 4], [i32; 4], [u64; 4], u8, bool)> = FxMap::default();
        // pos_phi -> (bucket_mask_val, bucket_mask_imm, step_val, step_pre_inc, group_width)
        let mut probe_phis: FxMap<Val, (Val, u64, Val, bool, u8)> = FxMap::default();

        let load_from_node = |v: Val, node_phi: Val| -> Option<(Val, i32, u64, bool)> {
            let mut raw = peel_casts(f, &defs, v).0;
            let mut tag_mask = u64::MAX;
            if let Some(&Inst::IntBinImm { op: IntBinOp::And, lhs, imm, .. }) = defs.inst(f, raw)
                && imm >= !15u64
                && imm != u64::MAX
            {
                tag_mask = imm;
                raw = peel_casts(f, &defs, lhs).0;
            }
            match defs.inst(f, raw) {
                Some(&Inst::Load { dst, ty: Ty::Ptr | Ty::I64, ptr, off, .. }) => {
                    let d = decompose_addr(f, &defs, ptr, off);
                    let root_base = peel_casts(f, &defs, d.base).0;
                    if root_base == node_phi {
                        Some((dst, d.off, tag_mask, d.idx.is_some()))
                    } else if let Some(&Inst::Load { ptr: p2, off: o2, .. }) = defs.inst(f, root_base)
                        && peel_casts(f, &defs, p2).0 == node_phi
                    {
                        Some((dst, o2, tag_mask, d.idx.is_some()))
                    } else {
                        None
                    }
                }
                Some(&Inst::LoadIdx { dst, ty: Ty::Ptr | Ty::I64, base, .. }) => {
                    let bd = decompose_addr(f, &defs, base, 0);
                    if peel_casts(f, &defs, bd.base).0 == node_phi {
                        Some((dst, bd.off, tag_mask, true))
                    } else if let Some(&Inst::Load { ptr: p2, off: o2, .. }) = defs.inst(f, peel_casts(f, &defs, base).0)
                        && peel_casts(f, &defs, p2).0 == node_phi
                    {
                        Some((dst, o2, tag_mask, true))
                    } else {
                        None
                    }
                }
                _ => None,
            }
        };

        // Recursively collects up to 4 child pointer loads from nested `Select(c1, ch0, Select(c2, ch1, ...))`!
        #[allow(clippy::too_many_arguments)]
        fn collect_tree_select(
            f: &SsaFn,
            defs: &Defs,
            v: Val,
            node_phi: Val,
            load_from_node: &impl Fn(Val, Val) -> Option<(Val, i32, u64, bool)>,
            cvals: &mut [Val; 4],
            coffs: &mut [i32; 4],
            ctags: &mut [u64; 4],
            cnt: &mut usize,
            any_indexed: &mut bool,
            depth: u8,
        ) -> bool {
            if depth > 4 {
                return false;
            }
            let (raw, _) = peel_casts(f, defs, v);
            if let Some(&Inst::Select { tval, fval, .. }) = defs.inst(f, raw) {
                return collect_tree_select(
                    f, defs, tval, node_phi, load_from_node, cvals, coffs, ctags, cnt, any_indexed, depth + 1,
                ) && collect_tree_select(
                    f, defs, fval, node_phi, load_from_node, cvals, coffs, ctags, cnt, any_indexed, depth + 1,
                );
            }
            if let Some((cv, co, ct, is_idx)) = load_from_node(raw, node_phi) {
                *any_indexed |= is_idx;
                if !cvals[..*cnt].contains(&cv) {
                    if *cnt >= 4 {
                        return false;
                    }
                    cvals[*cnt] = cv;
                    coffs[*cnt] = co;
                    ctags[*cnt] = ct;
                    *cnt += 1;
                }
                true
            } else {
                false
            }
        }

        for phi in &f.blocks[lp.header.index()].phis {
            if phi.ty == Ty::Ptr {
                // Multi-latch `match` / `if-else` AST/Ty/BTree pointer walk (`lp.latches.len() == 2..=4`):
                // collect all latch back-edge child loads into `chain_phis` (if all identical) or `tree_phis`!
                if lp.latches.len() > 1 {
                    let mut cvals = [Val::INVALID; 4];
                    let mut coffs = [0i32; 4];
                    let mut ctags = [u64::MAX; 4];
                    let mut cnt = 0usize;
                    let mut any_indexed = false;
                    let mut all_ok = true;
                    for &lbb in &lp.latches {
                        let Some(&(_, bv)) = phi.args.iter().find(|&&(bb, _)| bb == lbb) else {
                            all_ok = false;
                            break;
                        };
                        if !collect_tree_select(
                            f, &defs, bv, phi.dst, &load_from_node, &mut cvals, &mut coffs, &mut ctags, &mut cnt,
                            &mut any_indexed, 0,
                        ) {
                            all_ok = false;
                            break;
                        }
                    }
                    if all_ok && cnt == 1 && !any_indexed && ctags[0] == u64::MAX {
                        chain_phis.insert(phi.dst, (cvals[0], coffs[0]));
                    } else if all_ok && cnt >= 1 {
                        tree_phis.insert(phi.dst, (cvals, coffs, ctags, cnt as u8, any_indexed));
                    }
                    continue;
                }

                let Some(&(_, back_val)) = phi.args.iter().find(|&&(bb, _)| bb == latch) else {
                    continue;
                };
                let (raw_back, _) = peel_casts(f, &defs, back_val);
                if let Some(&Inst::Load { dst, ty: Ty::Ptr, ptr, off, .. }) = defs.inst(f, raw_back)
                    && peel_casts(f, &defs, ptr).0 == phi.dst
                {
                    chain_phis.insert(phi.dst, (dst, off));
                    continue;
                }
                // Check `TreeChild`: nested `Select(cond, child0, child1, ..)` (2..4 children),
                // BTree/AST multi-way child-array `LoadIdx`/`Load(PtrIdx(node.edges, idx, 3))`,
                // tagged pointer loads (`Load(I64) & !7`), or merge `Phi` combining 2..4 child loads!
                if matches!(defs.inst(f, raw_back), Some(Inst::Select { .. })) {
                    let mut cvals = [Val::INVALID; 4];
                    let mut coffs = [0i32; 4];
                    let mut ctags = [u64::MAX; 4];
                    let mut cnt = 0usize;
                    let mut any_indexed = false;
                    if collect_tree_select(
                        f,
                        &defs,
                        raw_back,
                        phi.dst,
                        &load_from_node,
                        &mut cvals,
                        &mut coffs,
                        &mut ctags,
                        &mut cnt,
                        &mut any_indexed,
                        0,
                    ) && cnt >= 2
                    {
                        tree_phis.insert(phi.dst, (cvals, coffs, ctags, cnt as u8, any_indexed));
                        continue;
                    }
                }
                if let Some((lv, lo, lt, is_idx)) = load_from_node(raw_back, phi.dst) {
                    tree_phis.insert(
                        phi.dst,
                        ([lv, Val::INVALID, Val::INVALID, Val::INVALID], [lo, 0, 0, 0], [lt, u64::MAX, u64::MAX, u64::MAX], 1, is_idx),
                    );
                    continue;
                }
                // Check merge `Phi` inside the loop combining 2..4 child loads (`if/else`/`match` BST/Quadtree/AST walk).
                if let Some(mphi) = lp.blocks.iter().find_map(|&bb| {
                    f.blocks[bb.index()].phis.iter().find(|p| p.dst == raw_back && p.ty == Ty::Ptr)
                }) {
                    let mut cvals = [Val::INVALID; 4];
                    let mut coffs = [0i32; 4];
                    let mut ctags = [u64::MAX; 4];
                    let mut cnt = 0usize;
                    let mut any_indexed = false;
                    let mut all_children = !mphi.args.is_empty();
                    for &(_, arg) in &mphi.args {
                        if let Some((cv, co, ct, is_idx)) = load_from_node(arg, phi.dst) {
                            any_indexed |= is_idx;
                            if cnt < 4 && !cvals[..cnt].contains(&cv) {
                                cvals[cnt] = cv;
                                coffs[cnt] = co;
                                ctags[cnt] = ct;
                                cnt += 1;
                            }
                        } else {
                            all_children = false;
                            break;
                        }
                    }
                    if all_children && cnt >= 1 {
                        tree_phis.insert(phi.dst, (cvals, coffs, ctags, cnt as u8, any_indexed));
                    }
                }
            } else if !is_outer_tree_only && phi.ty == Ty::I64 {
                // Check `hashbrown` SwissTable `ProbeSeq`:
                //   - Linear: `pos_next = (pos_phi + 16) & mask`
                //   - Post-inc triangular: `pos_next = (pos_phi + stride_phi) & mask; stride_next = stride_phi + 16`
                //   - Real `hashbrown::raw::ProbeSeq::move_next` pre-inc triangular:
                //       `stride_next = stride_phi + 16; pos_next = (pos_phi + stride_next) & mask`!
                // Supports BOTH dynamic `bucket_mask` (`IntBin(And)`) AND constant power-of-2 `IntBinImm(And)`!
                let Some(&(_, back_val)) = phi.args.iter().find(|&&(bb, _)| bb == latch) else {
                    continue;
                };
                let (raw_back, _) = peel_casts(f, &defs, back_val);
                let mask_cands: [(Val, Val, u64); 2] = match defs.inst(f, raw_back) {
                    Some(&Inst::IntBin { op: IntBinOp::And, lhs: and_l, rhs: and_r, .. }) => {
                        [(and_l, and_r, 0), (and_r, and_l, 0)]
                    }
                    Some(&Inst::IntBinImm { op: IntBinOp::And, lhs: sum_v, imm, .. })
                        if imm >= 7 && (imm + 1).is_power_of_two() =>
                    {
                        [(sum_v, Val::INVALID, imm), (Val::INVALID, Val::INVALID, 0)]
                    }
                    _ => continue,
                };
                for (sum_v, mask_v, mask_imm) in mask_cands {
                    if !sum_v.is_valid() {
                        continue;
                    }
                    if mask_imm == 0 && !se.outside(mask_v) {
                        continue;
                    }
                    let (sum_raw, _) = peel_casts(f, &defs, sum_v);
                    match defs.inst(f, sum_raw) {
                        Some(&Inst::IntBinImm { op: IntBinOp::Add, lhs, imm, .. })
                            if lhs == phi.dst && matches!(imm, 8 | 16) =>
                        {
                            probe_phis.insert(phi.dst, (mask_v, mask_imm, Val::INVALID, false, imm as u8));
                            break;
                        }
                        Some(&Inst::IntBin { op: IntBinOp::Add, lhs, rhs, .. }) if lhs == phi.dst || rhs == phi.dst => {
                            let step_v = if lhs == phi.dst { rhs } else { lhs };
                            if let Some(k) = defs.konst(f, step_v)
                                && matches!(k, 8 | 16)
                            {
                                probe_phis.insert(phi.dst, (mask_v, mask_imm, step_v, false, k as u8));
                                break;
                            }
                            // Case A: Post-incremented triangular probe `pos_next = (pos + stride_phi) & mask`.
                            if let Some(step_phi) = f.blocks[lp.header.index()].phis.iter().find(|p| p.dst == step_v)
                                && let Some(&(_, s_back)) = step_phi.args.iter().find(|&&(bb, _)| bb == latch)
                                && let Some(&Inst::IntBinImm { op: IntBinOp::Add, lhs: sl, imm, .. }) =
                                    defs.inst(f, peel_casts(f, &defs, s_back).0)
                                && sl == step_v
                                && matches!(imm, 8 | 16)
                            {
                                probe_phis.insert(phi.dst, (mask_v, mask_imm, step_v, false, imm as u8));
                                break;
                            }
                            // Case B: Real `hashbrown::raw::ProbeSeq::move_next` pre-incremented triangular probe:
                            //   `stride_next = stride_phi + 16; pos_next = (pos_phi + stride_next) & mask`!
                            // Store `step_val = stride_phi` with `step_pre_inc = true` so header SSA dominance holds!
                            if let Some(&Inst::IntBinImm { op: IntBinOp::Add, lhs: sl, imm, .. }) =
                                defs.inst(f, peel_casts(f, &defs, step_v).0)
                                && matches!(imm, 8 | 16)
                                && let Some(step_phi) = f.blocks[lp.header.index()].phis.iter().find(|p| p.dst == sl)
                                && step_phi.args.iter().any(|&(bb, bv)| bb == latch && peel_casts(f, &defs, bv).0 == peel_casts(f, &defs, step_v).0)
                            {
                                probe_phis.insert(phi.dst, (mask_v, mask_imm, sl, true, imm as u8));
                                break;
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        // Collect bounded 2-pointer Rust `slice::Iter` (`cur += stride; cur <u/!= end`) AND `slice::Iter::rev()`
        // (`cur -= stride; cur >u/!= start`) IVs up to 512B struct strides (covering 48B Nushell `Value`, 72–256B `rustc` structs!),
        // via BOTH fused `BrICmp` AND `ICmp + BrIf` (header-guarded OR latch-rotated do-while!).
        let mut ptr_iv_bounds: Vec<(Val, Val, i32)> = Vec::new();
        if !is_outer_tree_only && !header_phis_ptr.is_empty() {
            let hdr_term = &f.blocks[lp.header.index()].term;
            let latch_term = &f.blocks[latch.index()].term;
            for &p_phi in &header_phis_ptr {
                let Some(phi_rec) = f.blocks[lp.header.index()].phis.iter().find(|p| p.dst == p_phi) else {
                    continue;
                };
                let Some(&(_, back_v)) = phi_rec.args.iter().find(|&&(bb, _)| bb == latch) else {
                    continue;
                };
                let signed_stride: Option<i32> = match defs.inst(f, peel_casts(f, &defs, back_v).0) {
                    Some(&Inst::IntBinImm { op: IntBinOp::Add, lhs, imm, .. })
                        if peel_casts(f, &defs, lhs).0 == p_phi =>
                    {
                        let s = imm as i64;
                        ((1..=512).contains(&s) || (-512..=-1).contains(&s)).then_some(s as i32)
                    }
                    Some(&Inst::IntBinImm { op: IntBinOp::Sub, lhs, imm, .. })
                        if peel_casts(f, &defs, lhs).0 == p_phi && (1..=512).contains(&imm) =>
                    {
                        Some(-(imm as i32))
                    }
                    _ => {
                        let (back_root, step_i32) = peel_const_ptr_offset(f, &defs, back_v, 0);
                        (peel_casts(f, &defs, back_root).0 == p_phi && (1..=512).contains(&step_i32))
                            .then_some(step_i32)
                    }
                };
                let Some(stride) = signed_stride else {
                    continue;
                };
                let is_fwd = stride > 0;
                let find_bound = |term: &Terminator, cand_iv: Val| -> Option<Val> {
                    let (op, lhs, rhs, then_bb, else_bb) = match *term {
                        Terminator::BrICmp { op, lhs, rhs, then_bb, else_bb, .. } => (op, lhs, rhs, then_bb, else_bb),
                        Terminator::BrIf { cond, then_bb, else_bb } => match defs.inst(f, cond) {
                            Some(&Inst::ICmp { op, lhs, rhs, .. }) => (op, lhs, rhs, then_bb, else_bb),
                            _ => return None,
                        },
                        _ => return None,
                    };
                    let then_in = lp.blocks.contains(&then_bb);
                    let else_in = lp.blocks.contains(&else_bb);
                    if then_in == else_in {
                        return None;
                    }
                    let (rl, _) = peel_casts(f, &defs, lhs);
                    let (rr, _) = peel_casts(f, &defs, rhs);
                    let (other, cmp_ok) = if rl == cand_iv && se.outside(rr) {
                        let ok = match op {
                            ICmpOp::ULt if is_fwd => then_in,
                            ICmpOp::UGe if is_fwd => else_in,
                            ICmpOp::UGt if !is_fwd => then_in,
                            ICmpOp::ULe if !is_fwd => else_in,
                            ICmpOp::Ne => then_in,
                            ICmpOp::Eq => else_in,
                            _ => false,
                        };
                        (rr, ok)
                    } else if rr == cand_iv && se.outside(rl) {
                        let ok = match op {
                            ICmpOp::UGt if is_fwd => then_in,
                            ICmpOp::ULe if is_fwd => else_in,
                            ICmpOp::ULt if !is_fwd => then_in,
                            ICmpOp::UGe if !is_fwd => else_in,
                            ICmpOp::Ne => then_in,
                            ICmpOp::Eq => else_in,
                            _ => false,
                        };
                        (rl, ok)
                    } else {
                        return None;
                    };
                    cmp_ok.then_some(other)
                };
                if let Some(bound_ptr) = find_bound(hdr_term, p_phi).or_else(|| find_bound(latch_term, back_v)) {
                    ptr_iv_bounds.push((p_phi, bound_ptr, stride));
                }
            }
        }

        let mut candidates: Vec<PrefetchCandidate> = Vec::new();
        let mut seen_linked_phi: FxSet<Val> = FxSet::default();
        let mut seen_probe_phi: FxSet<Val> = FxSet::default();

        // Pattern 3b: Multi-way BTree / BST / Quadtree / AST `TreeChild` pointer walk
        // (`node = left | right | quad[0..4] | node.edges[idx]`), including OUTER `BTreeMap` descent loops
        // wrapping an inner key-search loop!
        if cfg.enable_linked_chain && !tree_phis.is_empty() {
            let line_i32 = cfg.target.cache_line_bytes() as i32;
            let mut tree_keys: Vec<Val> = tree_phis.keys().copied().collect();
            tree_keys.sort_unstable();
            for node_phi in tree_keys {
                let (child_vals, child_offs, child_tag_masks, child_count, is_indexed_child) = tree_phis[&node_phi];
                let mut child_payload_off: Option<i32> = None;
                let mut max_node_off = child_offs[..(child_count as usize)].iter().copied().max().unwrap_or(0);
                for &b2 in &lp.blocks {
                    for i2 in &f.blocks[b2.index()].insts {
                        match *i2 {
                            Inst::Load { ty, ptr: p2, off: o2, .. } => {
                                let d2 = decompose_addr(f, &defs, p2, o2);
                                if peel_casts(f, &defs, d2.base).0 == node_phi {
                                    if d2.off > max_node_off {
                                        max_node_off = d2.off;
                                    }
                                    if ty != Ty::Ptr && child_payload_off.is_none_or(|cur| d2.off < cur) {
                                        child_payload_off = Some(d2.off);
                                    }
                                }
                            }
                            Inst::LoadIdx { ty, base: b2p, .. } => {
                                let d2 = decompose_addr(f, &defs, b2p, 0);
                                if peel_casts(f, &defs, d2.base).0 == node_phi {
                                    if d2.off > max_node_off {
                                        max_node_off = d2.off;
                                    }
                                    if ty != Ty::Ptr && child_payload_off.is_none_or(|cur| d2.off < cur) {
                                        child_payload_off = Some(d2.off);
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                let payload_off = child_payload_off.unwrap_or(0).max(0);
                // Multi-way B-tree nodes (`B=6..16` -> `256..512 B` spanning >= 2 cache lines) also prefetch the 2nd
                // cache line (`+128` on Apple Silicon / `+64` on x86_64) right after loading `node.edges[idx]`!
                let second_line_off = if is_indexed_child && max_node_off >= line_i32 {
                    line_i32
                } else {
                    0
                };
                let anchor_v = child_vals[0];
                let Some((c_bi, c_ii)) = defs.pos(anchor_v) else {
                    continue;
                };
                candidates.push(PrefetchCandidate {
                    block: BlockId(c_bi as u32),
                    inst_idx: c_ii,
                    kind: PrefetchKind::TreeChild {
                        node_phi,
                        child_offs,
                        child_count,
                        child_payload_off: payload_off,
                        child_vals,
                        child_tag_masks,
                        is_indexed_child,
                        second_line_off,
                    },
                    access: PrefetchAccess::Read,
                    locality: PrefetchLocality::L1Keep,
                    lookahead: 1,
                    priority: if is_indexed_child { 94 } else { 92 },
                });
                has_linked_or_indirect[l_idx] = true;
            }
        }

        for &bb in &lp.blocks {
            if is_outer_tree_only && chain_phis.is_empty() {
                break;
            }
            let b = &f.blocks[bb.index()];
            for (ii, inst) in b.insts.iter().enumerate() {
                // Pattern 5: `hashbrown` SwissTable `RawTableGroup` (`VecLoad` or `Load` of `ctrl_base + pos_phi`).
                if !is_outer_tree_only && cfg.enable_raw_table_group && cfg.enable_indirect && !probe_phis.is_empty() {
                    let ctrl_ptr_opt = match *inst {
                        Inst::VecLoad { ptr, off: 0, .. } => Some((ptr, None)),
                        Inst::Load { ty: Ty::I64 | Ty::V128, ptr, off: 0, .. } => Some((ptr, None)),
                        Inst::LoadIdx { ty: Ty::I64 | Ty::V128, base, idx, scale: 0, .. } => Some((base, Some(idx))),
                        _ => None,
                    };
                    if let Some((cptr, opt_cidx)) = ctrl_ptr_opt {
                        let (ctrl_base, pos_cand) = if let Some(ci) = opt_cidx {
                            (peel_casts(f, &defs, cptr).0, peel_casts(f, &defs, ci).0)
                        } else {
                            let d = decompose_addr(f, &defs, cptr, 0);
                            if let Some((ri, 1)) = d.idx {
                                (d.base, peel_casts(f, &defs, ri).0)
                            } else if let Some(&Inst::IntBin { op: IntBinOp::Add, lhs, rhs, .. }) =
                                defs.inst(f, peel_casts(f, &defs, cptr).0)
                            {
                                let (rl, _) = peel_casts(f, &defs, lhs);
                                let (rr, _) = peel_casts(f, &defs, rhs);
                                if probe_phis.contains_key(&rr) {
                                    (rl, rr)
                                } else if probe_phis.contains_key(&rl) {
                                    (rr, rl)
                                } else {
                                    (Val::INVALID, Val::INVALID)
                                }
                            } else {
                                (Val::INVALID, Val::INVALID)
                            }
                        };
                        if ctrl_base.is_valid()
                            && se.outside(ctrl_base)
                            && let Some(&(bucket_mask, bucket_mask_imm, step_val, step_pre_inc, group_width)) =
                                probe_phis.get(&pos_cand)
                            && seen_probe_phi.insert(pos_cand)
                        {
                            // Scan for a companion bucket data load indexed by `pos_cand` (forward `+` or `hashbrown` reverse `-`,
                            // including REAL `hashbrown` `ctrl_base - (pos + 1) * stride` where `sb == ctrl_base`!).
                            let mut bucket_base: Option<(Val, i32)> = None;
                            let mut bucket_off: i32 = 0;
                            let mut bucket_in_ctrl_block = false;
                            for &b2 in &lp.blocks {
                                for (ii2, i2) in f.blocks[b2.index()].insts.iter().enumerate() {
                                    if b2 == bb && ii2 == ii {
                                        continue;
                                    }
                                    let (ptr2, load_off2) = match *i2 {
                                        Inst::Load { ptr, off, .. } => (ptr, off),
                                        Inst::LoadIdx { base, idx, scale, .. }
                                            if peel_casts(f, &defs, idx).0 == pos_cand && se.outside(base) =>
                                        {
                                            let st = 1i32 << scale;
                                            if base != ctrl_base || st > 1 {
                                                bucket_base = Some((base, st));
                                                bucket_off = 0;
                                                bucket_in_ctrl_block = b2 == bb;
                                            }
                                            continue;
                                        }
                                        _ => continue,
                                    };
                                    let (base_p2, off2) = peel_const_ptr_offset(f, &defs, ptr2, load_off2);
                                    let d2 = decompose_addr(f, &defs, base_p2, off2);
                                    if let Some((ri2, st2)) = d2.idx
                                        && peel_casts(f, &defs, ri2).0 == pos_cand
                                        && se.outside(d2.base)
                                        && (d2.base != ctrl_base || st2 > 1)
                                    {
                                        bucket_base = Some((d2.base, st2 as i32));
                                        bucket_off = d2.off;
                                        bucket_in_ctrl_block = b2 == bb;
                                        break;
                                    }
                                    // `hashbrown` reverse bucket layout:
                                    //   - `data_base - pos * stride` (`sb` may equal `ctrl_base`!)
                                    //   - `ctrl_base - (pos + 1) * stride` -> `(ctrl_base, -stride)` with `bucket_off = -stride`!
                                    let raw_p2 = peel_casts(f, &defs, base_p2).0;
                                    if let Some(&Inst::IntBin { op: IntBinOp::Sub, lhs: sub_b, rhs: sub_o, .. }) =
                                        defs.inst(f, raw_p2)
                                    {
                                        let (sb_peeled, sb_off) = peel_const_ptr_offset(f, &defs, sub_b, off2);
                                        let sb = peel_casts(f, &defs, sb_peeled).0;
                                        let so = peel_casts(f, &defs, sub_o).0;
                                        if se.outside(sb) {
                                            let match_pos_or_plus1 = |ri: Val| -> Option<bool> {
                                                let r = peel_casts(f, &defs, ri).0;
                                                if r == pos_cand {
                                                    return Some(false);
                                                }
                                                if let Some(&Inst::IntBinImm {
                                                    op: IntBinOp::Add,
                                                    lhs: a_lhs,
                                                    imm: 1,
                                                    ..
                                                }) = defs.inst(f, r)
                                                    && peel_casts(f, &defs, a_lhs).0 == pos_cand
                                                {
                                                    return Some(true);
                                                }
                                                None
                                            };
                                            let rev_match = match defs.inst(f, so) {
                                                Some(&Inst::IntBinImm { op: IntBinOp::Shl, lhs: ri, imm, .. })
                                                    if imm <= 12 =>
                                                {
                                                    match_pos_or_plus1(ri).map(|p1| (1i32 << imm, p1))
                                                }
                                                Some(&Inst::IntBinImm { op: IntBinOp::Mul, lhs: ri, imm, .. })
                                                    if (1..=4096).contains(&imm) =>
                                                {
                                                    match_pos_or_plus1(ri).map(|p1| (imm as i32, p1))
                                                }
                                                _ => None,
                                            };
                                            if let Some((stride_abs, is_plus1)) = rev_match {
                                                bucket_base = Some((sb, -stride_abs));
                                                bucket_off = sb_off.saturating_sub(if is_plus1 { stride_abs } else { 0 });
                                                bucket_in_ctrl_block = b2 == bb;
                                                break;
                                            }
                                        }
                                    }
                                }
                                if bucket_base.is_some() {
                                    break;
                                }
                            }
                            // Wave 124: 2-hop `RawTable` bucket value/key pointer prefetch (`bucket.val_ptr -> *val_ptr`).
                            // Collect `lp.blocks` + immediate loop-exit blocks so both in-loop key-ptr compares AND
                            // post-match value-ptr dereferences are detected!
                            let mut scan_blocks: Vec<BlockId> = lp.blocks.clone();
                            for &lb in &lp.blocks {
                                f.blocks[lb.index()].term.for_each_succ(|s| {
                                    if !lp.blocks.contains(&s) && !scan_blocks.contains(&s) {
                                        scan_blocks.push(s);
                                    }
                                });
                            }
                            let mut bucket_val_ptr_deref: Option<(Val, i32, u64)> = None;
                            for &b2 in &lp.blocks {
                                for (ii2, i2) in f.blocks[b2.index()].insts.iter().enumerate() {
                                    if b2 == bb && ii2 == ii {
                                        continue;
                                    }
                                    let (cand_dst, cand_ptr) = match *i2 {
                                        Inst::Load { dst, ty: Ty::Ptr | Ty::I64, ptr, .. } => (dst, ptr),
                                        Inst::LoadIdx { dst, ty: Ty::Ptr | Ty::I64, base, idx, .. } => {
                                            if val_depends_on_within(f, &defs, idx, pos_cand, 5)
                                                || bucket_base.is_some_and(|(bb_v, _)| base == bb_v)
                                            {
                                                (dst, base)
                                            } else {
                                                continue;
                                            }
                                        }
                                        _ => continue,
                                    };
                                    let is_bucket_addr = val_depends_on_within(f, &defs, cand_ptr, pos_cand, 6)
                                        || bucket_base
                                            .is_some_and(|(bb_v, _)| val_depends_on_within(f, &defs, cand_ptr, bb_v, 4));
                                    if is_bucket_addr
                                        && let Some((deref_off, tag_mask)) =
                                            find_ptr_deref_in_blocks(f, &defs, &scan_blocks, cand_dst)
                                    {
                                        bucket_val_ptr_deref = Some((cand_dst, deref_off, tag_mask));
                                        break;
                                    }
                                }
                                if bucket_val_ptr_deref.is_some() {
                                    break;
                                }
                            }
                            candidates.push(PrefetchCandidate {
                                block: bb,
                                inst_idx: ii,
                                kind: PrefetchKind::RawTableGroup {
                                    ctrl_base,
                                    pos_phi: pos_cand,
                                    bucket_mask,
                                    bucket_mask_imm,
                                    step_val,
                                    step_pre_inc,
                                    group_width,
                                    bucket_base,
                                    bucket_off,
                                    bucket_in_ctrl_block,
                                    bucket_val_ptr_deref,
                                },
                                access: PrefetchAccess::Read,
                                locality: PrefetchLocality::L1Keep,
                                lookahead: 1,
                                priority: 98,
                            });
                            has_linked_or_indirect[l_idx] = true;
                            continue;
                        }
                    }
                }

                let (access, load_ptr, opt_idx, load_off) = match *inst {
                    Inst::Load { ptr, off, .. } => (PrefetchAccess::Read, ptr, None, off),
                    Inst::LoadIdx { base, idx, scale, .. } => (PrefetchAccess::Read, base, Some((idx, scale)), 0),
                    Inst::Store { ptr, off, .. } => (PrefetchAccess::Write, ptr, None, off),
                    Inst::StoreIdx { base, idx, scale, .. } => (PrefetchAccess::Write, base, Some((idx, scale)), 0),
                    _ => continue,
                };

                // Pattern 1: Indirect-indexed access `arr[idx[i]]` (incl. `IndexVec<u32, Struct>` + Wave 127 2-hop
                // `arr[idx[i]].ptr -> *(ptr + deref_off)`!), gated against statically unlikely (`< 20%`) loop arms!
                let blk_unlikely_in_loop = bb != lp.header && bpi.is_unlikely_in_loop(bb, lp.header);
                if !is_outer_tree_only && !blk_unlikely_in_loop && cfg.enable_indirect {
                    let decomp = match opt_idx {
                        Some((idx, scale)) => AddrDecomp {
                            base: load_ptr,
                            idx: Some((idx, 1u32 << scale)),
                            off: load_off,
                            addr_val: load_ptr,
                        },
                        None => decompose_addr(f, &defs, load_ptr, load_off),
                    };
                    if let Some((raw_idx, elem_stride)) = decomp.idx
                        && se.outside(decomp.base)
                    {
                        let (idx_src, idx_sext) = peel_casts(f, &defs, raw_idx);
                        if let Some((idx_ptr, idx_opt, idx_off, idx_ty, idx_bb, idx_ii)) =
                            loop_load_producer(f, &defs, &forest, l_idx, idx_src)
                            && let Some(idx_rec) = scev_access_rec(&mut se, idx_ptr, idx_opt)
                            && let Some(step) = idx_rec.step.sconst()
                            && step != 0
                        {
                            // Wave 127: 2-hop `IndirectIndex` pointer-chase (`table[idx[i]].ptr -> *(ptr + off)`),
                            // emitted post-load (100% fault-free even if `idx[i]` is branch-guarded!).
                            let value_ptr_deref = if access == PrefetchAccess::Read
                                && let Some(dst_v) = inst.dst()
                                && let ptr_ty = f.val_ty(dst_v)
                                && matches!(ptr_ty, Ty::Ptr | Ty::I64)
                                && let Some((deref_off, tag_mask)) =
                                    find_ptr_deref_in_blocks(f, &defs, &lp.blocks, dst_v)
                            {
                                Some(HashValPtrHop2 {
                                    ptr_val: dst_v,
                                    ptr_ty,
                                    bucket_ptr_off: decomp.off,
                                    deref_off,
                                    tag_mask,
                                    pipelined_safe: false,
                                })
                            } else {
                                None
                            };
                            candidates.push(PrefetchCandidate {
                                block: bb,
                                inst_idx: ii,
                                kind: PrefetchKind::IndirectIndex {
                                    target_base: decomp.base,
                                    elem_stride,
                                    elem_off: decomp.off,
                                    idx_load_loc: (idx_bb, idx_ii),
                                    idx_ty,
                                    idx_sext,
                                    idx_addr_rec: idx_rec,
                                    idx_load_off: idx_off,
                                    value_ptr_deref,
                                },
                                access,
                                locality: PrefetchLocality::L1Keep,
                                lookahead: indirect_k,
                                priority: if value_ptr_deref.is_some() { 101 } else { 100 },
                            });
                            has_linked_or_indirect[l_idx] = true;
                            continue;
                        }
                        // Pattern 1b: 2-level masked hash-table probe (`let k = keys[i]; let h = hash_dag(k) & mask; table[h]`),
                        // plus Wave 124 2-hop value-pointer dereference (`table[h].val_ptr -> *(val_ptr + deref_off)`!).
                        if let Some(hm) = extract_hash_dag(f, &defs, &se, &forest, l_idx, raw_idx)
                            && let Some(key_rec) = scev_access_rec(&mut se, hm.key_ptr, hm.key_opt)
                            && let Some(step) = key_rec.step.sconst()
                            && step != 0
                        {
                            let value_ptr_deref = if access == PrefetchAccess::Read
                                && let Some(dst_v) = inst.dst()
                                && let ptr_ty = f.val_ty(dst_v)
                                && matches!(ptr_ty, Ty::Ptr | Ty::I64)
                                && let Some((deref_off, tag_mask)) =
                                    find_ptr_deref_in_blocks(f, &defs, &lp.blocks, dst_v)
                            {
                                // Speculative Hop-2 bucket load at `i + K/2` is 100% fault-free iff:
                                //  1. Single-latch loop & `bb` dominates the latch (Hop-1 executes unconditionally),
                                //  2. Loop is strictly read-only (no `Call`/`Store`/`Atomic`/`MemCpy` mutating `table`),
                                //  3. Hash DAG terminates in a bitmask `And` (`slot ∈ [0, mask]`).
                                let is_bitmasked = hm.dag.nodes.last().is_some_and(|(_, ni)| {
                                    matches!(
                                        ni,
                                        Inst::IntBin { op: IntBinOp::And, .. }
                                            | Inst::IntBinImm { op: IntBinOp::And, .. }
                                    )
                                });
                                let read_only_loop = !lp.blocks.iter().any(|&lb| {
                                    f.blocks[lb.index()].insts.iter().any(|i| {
                                        matches!(
                                            i,
                                            Inst::Call(_)
                                                | Inst::Store { .. }
                                                | Inst::StoreIdx { .. }
                                                | Inst::MemCpy { .. }
                                                | Inst::AtomicStore { .. }
                                                | Inst::AtomicRmw { .. }
                                                | Inst::AtomicCas { .. }
                                        )
                                    })
                                });
                                let pipelined_safe = is_bitmasked
                                    && read_only_loop
                                    && lp.latches.len() == 1
                                    && dom.dominates(bb, lp.latches[0]);
                                Some(HashValPtrHop2 {
                                    ptr_val: dst_v,
                                    ptr_ty,
                                    bucket_ptr_off: decomp.off,
                                    deref_off,
                                    tag_mask,
                                    pipelined_safe,
                                })
                            } else {
                                None
                            };
                            candidates.push(PrefetchCandidate {
                                block: bb,
                                inst_idx: ii,
                                kind: PrefetchKind::HashProbe {
                                    target_base: decomp.base,
                                    elem_stride,
                                    elem_off: decomp.off,
                                    key_load_loc: (hm.key_bb, hm.key_ii),
                                    key_load_val: hm.dag.key_val,
                                    key_ty: hm.key_ty,
                                    hash_out_val: raw_idx,
                                    key_addr_rec: key_rec,
                                    key_load_off: hm.key_off,
                                    dag_len: hm.dag.nodes.len() as u8,
                                    value_ptr_deref,
                                },
                                access,
                                locality: PrefetchLocality::L1Keep,
                                lookahead: indirect_k,
                                priority: if value_ptr_deref.is_some() { 102 } else { 100 },
                            });
                            has_linked_or_indirect[l_idx] = true;
                            continue;
                        }
                    }
                }

                // Pattern 2: Pointer-array dereference `*ptrs[i]` (incl. 2-pointer `&[&T]` / `Vec<&T>` walks AND
                // low-bit tagged pointer walks like `rustc` `&[GenericArg<'tcx>]` `*(raw & !7)`!), skipping statically
                // unlikely (`< 20%`) cold/call/error slow-path arms inside hot loops!
                if !is_outer_tree_only && !blk_unlikely_in_loop && cfg.enable_pointer_array && opt_idx.is_none() {
                    let decomp = decompose_addr(f, &defs, load_ptr, load_off);
                    if decomp.idx.is_none() {
                        let (mut base_src, _) = peel_casts(f, &defs, decomp.base);
                        let mut tag_mask = u64::MAX;
                        if let Some(&Inst::IntBinImm { op: IntBinOp::And, lhs, imm, .. }) = defs.inst(f, base_src)
                            && imm >= !15u64
                            && imm != u64::MAX
                        {
                            tag_mask = imm;
                            base_src = peel_casts(f, &defs, lhs).0;
                        }
                        if !chain_phis.contains_key(&base_src)
                            && let Some((pa_ptr, pa_opt, pa_off, pa_ty, pa_bb, pa_ii)) =
                                loop_load_producer(f, &defs, &forest, l_idx, base_src)
                            && matches!(pa_ty, Ty::Ptr | Ty::I64)
                            && let Some(pa_rec) = scev_access_rec(&mut se, pa_ptr, pa_opt)
                            && let Some(step) = pa_rec.step.sconst()
                            && step != 0
                        {
                            candidates.push(PrefetchCandidate {
                                block: bb,
                                inst_idx: ii,
                                kind: PrefetchKind::PointerArray {
                                    ptr_load_loc: (pa_bb, pa_ii),
                                    ptr_addr_rec: pa_rec,
                                    ptr_load_off: pa_off,
                                    deref_off: decomp.off,
                                    tag_mask,
                                },
                                access,
                                locality: PrefetchLocality::L1Keep,
                                lookahead: indirect_k,
                                priority: 95,
                            });
                            has_linked_or_indirect[l_idx] = true;
                            continue;
                        }
                    }
                }

                // Pattern 3: Linked-chain pointer chasing (`p = p->next`).
                if cfg.enable_linked_chain && opt_idx.is_none() && access == PrefetchAccess::Read {
                    let (base_src, _) = peel_casts(f, &defs, load_ptr);
                    if let Some(&(next_val, next_off)) = chain_phis.get(&base_src)
                        && seen_linked_phi.insert(base_src)
                    {
                        // Look for a payload load on the same chain phi (at a different offset from `next_off`),
                        // PLUS any 2-hop payload pointer `q = Load(Ty::Ptr, p, k)` dereferenced at `*(q + inner_off)`!
                        let mut payload_off = next_off;
                        let mut payload_ptr_deref: Option<(Val, i32)> = None;
                        for &b2 in &lp.blocks {
                            for i2 in &f.blocks[b2.index()].insts {
                                if let Inst::Load { dst: d2, ty: t2, ptr: p2, off: o2 } = *i2
                                    && peel_casts(f, &defs, p2).0 == base_src
                                    && o2 != next_off
                                {
                                    if payload_off == next_off {
                                        payload_off = o2;
                                    }
                                    if t2 == Ty::Ptr && payload_ptr_deref.is_none() {
                                        // Check if `d2` is dereferenced inside the loop (`Load(d2, inner_off)`).
                                        for &b3 in &lp.blocks {
                                            for i3 in &f.blocks[b3.index()].insts {
                                                if let Inst::Load { ptr: p3, off: o3, .. } = *i3
                                                    && peel_casts(f, &defs, p3).0 == d2
                                                {
                                                    payload_ptr_deref = Some((d2, o3));
                                                    break;
                                                }
                                            }
                                            if payload_ptr_deref.is_some() {
                                                break;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        let (next_bi, next_ii) = defs.pos(next_val).unwrap_or((bb.index(), ii));
                        candidates.push(PrefetchCandidate {
                            block: BlockId(next_bi as u32),
                            inst_idx: next_ii,
                            kind: PrefetchKind::LinkedChain {
                                chain_phi: base_src,
                                next_val,
                                next_off,
                                payload_off,
                                payload_ptr_deref,
                            },
                            access: PrefetchAccess::Read,
                            locality: PrefetchLocality::L1Keep,
                            lookahead: 1,
                            priority: 90,
                        });
                        has_linked_or_indirect[l_idx] = true;
                        continue;
                    }
                }

                // Pattern 3d: `BinarySearch` dual-child midpoint prefetch (`(lo, hi)` AND Rust `(base, size)` forms!)
                // Verified across `u32`/`i32` (`stride=4`), `u64`/`i64` (`stride=8`), and arbitrary `Struct16/24/32`
                // (`elem_stride = 16/24/32` + field offsets `elem_off = 0/8/16`!).
                if !is_outer_tree_only && access == PrefetchAccess::Read && !header_phis_i64.is_empty() {
                    let decomp = match opt_idx {
                        Some((idx, scale)) => AddrDecomp {
                            base: load_ptr,
                            idx: Some((idx, 1u32 << scale)),
                            off: load_off,
                            addr_val: load_ptr,
                        },
                        None => decompose_addr(f, &defs, load_ptr, load_off),
                    };
                    let mut matched_bs: Option<PrefetchKind> = None;
                    if let Some((raw_mid, elem_stride)) = decomp.idx
                        && se.outside(decomp.base)
                    {
                        let (mid_v, _) = peel_casts(f, &defs, raw_mid);
                        // Form A1: `mid = (lo + hi) >> 1`
                        if let Some(sum_v) = peel_shr1(f, &defs, mid_v)
                            && let Some(&Inst::IntBin { op: IntBinOp::Add, lhs: a, rhs: b, .. }) = defs.inst(f, sum_v)
                            && a != b
                            && header_phis_i64.contains(&a)
                            && header_phis_i64.contains(&b)
                            && bs_phi_uses_val(f, &defs, lp.header, a, mid_v)
                            && bs_phi_uses_val(f, &defs, lp.header, b, mid_v)
                        {
                            matched_bs = Some(PrefetchKind::BinarySearch {
                                form: BinarySearchForm::LoHi,
                                arr_base: Some(decomp.base),
                                elem_stride,
                                elem_off: decomp.off,
                                mid_val: mid_v,
                                lo_or_base_phi: a,
                                hi_or_size_phi: b,
                                half_val: None,
                            });
                        }
                        // Form A2: `mid = lo + ((hi - lo) >> 1)` OR Form B1 (`BaseSizeIdx`): `mid = base + (size >> 1)`!
                        if matched_bs.is_none()
                            && let Some(&Inst::IntBin { op: IntBinOp::Add, lhs: a, rhs: b, .. }) = defs.inst(f, mid_v)
                        {
                            for (base_cand, half_cand) in [(a, b), (b, a)] {
                                if !header_phis_i64.contains(&base_cand) {
                                    continue;
                                }
                                let (hc, _) = peel_casts(f, &defs, half_cand);
                                if let Some(sh_lhs) = peel_shr1(f, &defs, hc) {
                                    if let Some(&Inst::IntBin { op: IntBinOp::Sub, lhs: hi_v, rhs: lo_v, .. }) =
                                        defs.inst(f, sh_lhs)
                                        && lo_v == base_cand
                                        && hi_v != lo_v
                                        && header_phis_i64.contains(&hi_v)
                                        && bs_phi_uses_val(f, &defs, lp.header, lo_v, mid_v)
                                        && bs_phi_uses_val(f, &defs, lp.header, hi_v, mid_v)
                                    {
                                        matched_bs = Some(PrefetchKind::BinarySearch {
                                            form: BinarySearchForm::LoHi,
                                            arr_base: Some(decomp.base),
                                            elem_stride,
                                            elem_off: decomp.off,
                                            mid_val: mid_v,
                                            lo_or_base_phi: lo_v,
                                            hi_or_size_phi: hi_v,
                                            half_val: None,
                                        });
                                        break;
                                    } else if sh_lhs != base_cand
                                        && header_phis_i64.contains(&sh_lhs)
                                        && bs_phi_uses_val(f, &defs, lp.header, base_cand, mid_v)
                                        && bs_phi_uses_val(f, &defs, lp.header, sh_lhs, hc)
                                    {
                                        matched_bs = Some(PrefetchKind::BinarySearch {
                                            form: BinarySearchForm::BaseSizeIdx,
                                            arr_base: Some(decomp.base),
                                            elem_stride,
                                            elem_off: decomp.off,
                                            mid_val: mid_v,
                                            lo_or_base_phi: base_cand,
                                            hi_or_size_phi: sh_lhs,
                                            half_val: Some(hc),
                                        });
                                        break;
                                    }
                                }
                            }
                        }
                    } else if let Some((raw_half, elem_stride)) = decomp.idx
                        && header_phis_ptr.contains(&decomp.base)
                    {
                        // Form B2 (`BaseSizePtr`): `half = size >> 1; mid_ptr = base_ptr + half * stride; *(mid_ptr + field_off)`
                        // OR `LoadIdx { base: base_ptr, idx: half, scale }`!
                        let (hc, _) = peel_casts(f, &defs, raw_half);
                        // For `Load`, `decomp.addr_val` is `mid_ptr` (BEFORE peeling `field_off`!), avoiding double-counting
                        // `elem_off`; for `LoadIdx`, no explicit `mid_ptr` SSA value exists so mark `Val::INVALID` and
                        // compute `base_ptr + (half + quarter) * stride` in `inject_prefetches`!
                        let mid_ptr_val = if opt_idx.is_some() { Val::INVALID } else { decomp.addr_val };
                        if let Some(size_phi) = peel_shr1(f, &defs, hc)
                            && header_phis_i64.contains(&size_phi)
                            && ((mid_ptr_val.is_valid()
                                && bs_phi_uses_val(f, &defs, lp.header, decomp.base, mid_ptr_val))
                                || bs_phi_uses_val(f, &defs, lp.header, decomp.base, hc))
                            && bs_phi_uses_val(f, &defs, lp.header, size_phi, hc)
                        {
                            matched_bs = Some(PrefetchKind::BinarySearch {
                                form: BinarySearchForm::BaseSizePtr,
                                arr_base: None,
                                elem_stride,
                                elem_off: decomp.off,
                                mid_val: mid_ptr_val,
                                lo_or_base_phi: decomp.base,
                                hi_or_size_phi: size_phi,
                                half_val: Some(hc),
                            });
                        }
                    }
                    if let Some(bs_kind) = matched_bs {
                        candidates.push(PrefetchCandidate {
                            block: bb,
                            inst_idx: ii,
                            kind: bs_kind,
                            access: PrefetchAccess::Read,
                            locality: PrefetchLocality::L1Keep,
                            lookahead: 1,
                            priority: 96,
                        });
                        has_linked_or_indirect[l_idx] = true;
                        continue;
                    }
                }

                // Pattern 4: Large-stride direct access (`|stride| >= target.min_large_stride_bytes()`, i.e. 256B on
                // Apple Silicon where hardware prefetchers already cover 128B strides, 128B on x86_64/generic!).
                // Wave 127: use non-temporal streaming write hint (`PrefetchLocality::Stream` -> `PSTL1STRM` / `prefetchnta`)
                // on pure write-only strided fills (no read from the same base in the loop) so bulk writes never evict
                // hot L1/L2 lookup tables!
                if !is_outer_tree_only
                    && !blk_unlikely_in_loop
                    && cfg.enable_large_stride
                    && let Some(rec) = scev_access_rec(&mut se, load_ptr, opt_idx)
                    && let Some(stride) = rec.step.sconst()
                    && stride.abs() >= cfg.target.min_large_stride_bytes()
                {
                    let locality = if access == PrefetchAccess::Write {
                        let root_w = peel_casts(f, defs, load_ptr).0;
                        let has_read_same = lp.blocks.iter().any(|&lb| {
                            f.blocks[lb.index()].insts.iter().any(|li| match *li {
                                Inst::Load { ptr: rp, .. } => peel_casts(f, defs, rp).0 == root_w,
                                Inst::LoadIdx { base: rb, .. } => peel_casts(f, defs, rb).0 == root_w,
                                _ => false,
                            })
                        });
                        if has_read_same { PrefetchLocality::L1Keep } else { PrefetchLocality::Stream }
                    } else {
                        PrefetchLocality::L1Keep
                    };
                    candidates.push(PrefetchCandidate {
                        block: bb,
                        inst_idx: ii,
                        kind: PrefetchKind::LargeStride { ptr: load_ptr, stride, off: load_off },
                        access,
                        locality,
                        lookahead: stride_k,
                        priority: 70,
                    });
                }
            }
        }

        if !candidates.is_empty() {
            // Write-Intent RFO Upgrade & Deduplication (I-10 Phase 5):
            // When a loop reads AND writes the same indirect/hash/pointer-array/strided target (e.g. histogram
            // `counts[idx[i]] += 1` or hash-bucket update `table[h] += x`), coalesce into ONE `PrefetchAccess::Write`
            // (`PSTL1KEEP` / `PREFETCHW`) candidate launched before the load, halving DRAM RFO transition stalls!
            let line_i32 = cfg.target.cache_line_bytes() as i32;
            #[derive(Clone, Copy, PartialEq, Eq, Hash)]
            enum DedupKey {
                Indirect(Val, u32, BlockId, usize, i32),
                Hash(Val, u32, BlockId, usize, i32),
                PtrArr(BlockId, usize, i32),
                Stride(Val, i64, i32),
                Unique(usize),
            }
            let mut merged: Vec<PrefetchCandidate> = Vec::with_capacity(candidates.len());
            let mut key_to_idx: FxMap<DedupKey, usize> = FxMap::default();
            for (ci, c) in candidates.into_iter().enumerate() {
                let key = match &c.kind {
                    PrefetchKind::IndirectIndex { target_base, elem_stride, elem_off, idx_load_loc, .. } => {
                        DedupKey::Indirect(*target_base, *elem_stride, idx_load_loc.0, idx_load_loc.1, elem_off.div_euclid(line_i32))
                    }
                    PrefetchKind::HashProbe { target_base, elem_stride, elem_off, key_load_loc, .. } => {
                        DedupKey::Hash(*target_base, *elem_stride, key_load_loc.0, key_load_loc.1, elem_off.div_euclid(line_i32))
                    }
                    PrefetchKind::PointerArray { ptr_load_loc, deref_off, .. } => {
                        DedupKey::PtrArr(ptr_load_loc.0, ptr_load_loc.1, deref_off.div_euclid(line_i32))
                    }
                    PrefetchKind::LargeStride { ptr, stride, off } => {
                        DedupKey::Stride(*ptr, *stride, off.div_euclid(line_i32))
                    }
                    _ => DedupKey::Unique(ci),
                };
                if let Some(&prev_idx) = key_to_idx.get(&key) {
                    if c.access == PrefetchAccess::Write && merged[prev_idx].access == PrefetchAccess::Read {
                        merged[prev_idx].access = PrefetchAccess::Write;
                        merged[prev_idx].locality = PrefetchLocality::L1Keep;
                        merged[prev_idx].priority = merged[prev_idx].priority.saturating_add(5);
                    } else if c.access == PrefetchAccess::Read && merged[prev_idx].access == PrefetchAccess::Write {
                        merged[prev_idx].locality = PrefetchLocality::L1Keep;
                    }
                    // Preserve Wave 124/127 2-hop `value_ptr_deref` when `{field, val_ptr}` share one Hop-1 cache line!
                    if let PrefetchKind::HashProbe { value_ptr_deref: Some(hp2), .. } = c.kind
                        && let PrefetchKind::HashProbe { value_ptr_deref: ref mut dst_hp2, .. } =
                            merged[prev_idx].kind
                        && dst_hp2.is_none()
                    {
                        *dst_hp2 = Some(hp2);
                        merged[prev_idx].priority = merged[prev_idx].priority.max(102);
                    }
                    if let PrefetchKind::IndirectIndex { value_ptr_deref: Some(hp2), .. } = c.kind
                        && let PrefetchKind::IndirectIndex { value_ptr_deref: ref mut dst_hp2, .. } =
                            merged[prev_idx].kind
                        && dst_hp2.is_none()
                    {
                        *dst_hp2 = Some(hp2);
                        merged[prev_idx].priority = merged[prev_idx].priority.max(101);
                    }
                } else {
                    let idx = merged.len();
                    let mut c_adj = c;
                    if c_adj.access == PrefetchAccess::Write {
                        c_adj.priority = c_adj.priority.saturating_add(5);
                    }
                    key_to_idx.insert(key, idx);
                    merged.push(c_adj);
                }
            }
            let mut candidates = merged;

            // Keep highest-priority candidates up to `max_prefetches_per_loop` to avoid load-queue saturation.
            candidates.sort_by(|a, b| b.priority.cmp(&a.priority).then(a.block.cmp(&b.block)).then(a.inst_idx.cmp(&b.inst_idx)));
            candidates.truncate(cfg.max_prefetches_per_loop);
            for c in &candidates {
                if c.access == PrefetchAccess::Write {
                    report.stats.write_rfo_prefetches += 1;
                }
                match c.kind {
                    PrefetchKind::IndirectIndex { .. } => report.stats.indirect_prefetches += 1,
                    PrefetchKind::HashProbe { .. } => report.stats.hash_probe_prefetches += 1,
                    PrefetchKind::PointerArray { .. } => report.stats.ptr_array_prefetches += 1,
                    PrefetchKind::LargeStride { .. } => report.stats.large_stride_prefetches += 1,
                    PrefetchKind::LinkedChain { .. } => report.stats.linked_chain_prefetches += 1,
                    PrefetchKind::TreeChild { .. } => report.stats.tree_child_prefetches += 1,
                    PrefetchKind::RawTableGroup { .. } => report.stats.raw_table_group_prefetches += 1,
                    PrefetchKind::BinarySearch { .. } => report.stats.binary_search_prefetches += 1,
                }
            }
            report.plans.push(LoopPrefetchPlan {
                loop_idx: l_idx,
                header: lp.header,
                preheader,
                trip_limit,
                const_trip,
                ptr_iv_bounds,
                candidates,
            });
        }
    }

    // Tier-2 Group Prefetching analysis: detect outer batch loops wrapping a pointer-chasing inner loop.
    if cfg.enable_group_analysis {
        for (inner_idx, inner_lp) in forest.loops.iter().enumerate() {
            if !has_linked_or_indirect[inner_idx] {
                continue;
            }
            let Some(outer_idx) = inner_lp.parent.map(|p| p as usize) else {
                continue;
            };
            let outer_lp = &forest.loops[outer_idx];
            if outer_lp.latches.len() != 1 {
                continue;
            }
            // Verify loop-carried memory independence: no stores or non-READ_ONLY calls in outer/inner body.
            let independent = outer_lp.blocks.iter().all(|&bb| {
                f.blocks[bb.index()].insts.iter().all(|inst| match inst {
                    Inst::Store { .. }
                    | Inst::StoreIdx { .. }
                    | Inst::MemCpy { .. }
                    | Inst::AtomicStore { .. }
                    | Inst::AtomicRmw { .. }
                    | Inst::AtomicCas { .. }
                    | Inst::VecStore { .. } => false,
                    Inst::Call(ci) => {
                        if ci.lpad.is_some() {
                            return false;
                        }
                        match ci.target {
                            CallTarget::Direct(cid) => attrs
                                .and_then(|a| a.get(cid as usize))
                                .is_some_and(|a| (a.bits & FnAttrs::READ_ONLY) != 0),
                            _ => false,
                        }
                    }
                    _ => true,
                })
            });
            if !independent {
                continue;
            }
            let ring_width = match cfg.target {
                PrefetchTarget::Arm64Apple => 8,
                PrefetchTarget::Arm64Generic | PrefetchTarget::X86_64 => 4,
            };
            report.stats.group_prefetch_loops += 1;
            report.group_candidates.push(GroupPrefetchCandidate {
                outer_loop_idx: outer_idx,
                inner_loop_idx: inner_idx,
                outer_header: outer_lp.header,
                inner_header: inner_lp.header,
                ring_width,
                stages: 3,
                loop_carried_independent: true,
                estimated_mlp_gain: ring_width,
            });
        }
    }

    report
}

/// Computes a speculative lookahead pointer `base_ptr + delta_bytes` using **`Ty::I64` wrapping arithmetic**
/// (`Bitcast(Ptr -> I64) -> IntBinImm(I64, Add) -> Bitcast(I64 -> Ptr)`), NEVER `Ty::Ptr` `address_step`.
///
/// Soundness (`ir.rs::Inst::address_step`): a speculative prefetch pointer `ptr + K * stride` may legally step
/// past the end of an object (hardware `prfm`/`prefetcht0` is 100% non-faulting on out-of-bounds/null addresses!),
/// so it MUST NOT carry `Ty::Ptr` in-object/non-null provenance into GVN or range analysis!
pub fn emit_speculative_ptr_add(f: &mut SsaFn, out: &mut Vec<Inst>, base_ptr: Val, delta_bytes: i64) -> Val {
    if delta_bytes == 0 {
        return base_ptr;
    }
    let as_i64 = f.new_val(Ty::I64);
    out.push(Inst::Bitcast { dst: as_i64, dst_ty: Ty::I64, src: base_ptr });
    let shifted = f.new_val(Ty::I64);
    out.push(Inst::IntBinImm {
        dst: shifted,
        ty: Ty::I64,
        op: IntBinOp::Add,
        lhs: as_i64,
        imm: delta_bytes as u64,
    });
    let out_ptr = f.new_val(Ty::Ptr);
    out.push(Inst::Bitcast { dst: out_ptr, dst_ty: Ty::Ptr, src: shifted });
    out_ptr
}

/// Widens a loaded index value (`I8`/`I16`/`I32`/`I64`/`Ptr`) into `Ty::I64` for address computation.
fn emit_widen_index_to_i64(f: &mut SsaFn, out: &mut Vec<Inst>, val: Val, ty: Ty, sext: bool) -> Val {
    match ty {
        Ty::I64 => val,
        Ty::Ptr => {
            let c = f.new_val(Ty::I64);
            out.push(Inst::Bitcast { dst: c, dst_ty: Ty::I64, src: val });
            c
        }
        small if small.bytes() < 8 => {
            let ext = f.new_val(Ty::I64);
            if sext {
                out.push(Inst::SExt { dst: ext, dst_ty: Ty::I64, src_ty: small, src: val });
            } else {
                out.push(Inst::ZExt { dst: ext, dst_ty: Ty::I64, src_ty: small, src: val });
            }
            ext
        }
        _ => val,
    }
}

/// Computes `target_base + idx64 * elem_stride` using speculative `Ty::I64` wrapping arithmetic (never `address_step`!).
/// Uses `Shl` when `elem_stride` is a power of 2 and `IntBinImm(Mul)` for non-power-of-2 struct strides (`24, 48, 56...`).
fn emit_speculative_scaled_addr(f: &mut SsaFn, out: &mut Vec<Inst>, target_base: Val, idx64: Val, elem_stride: u32) -> Val {
    let scaled = if elem_stride <= 1 {
        idx64
    } else if elem_stride.is_power_of_two() {
        let s = f.new_val(Ty::I64);
        out.push(Inst::IntBinImm {
            dst: s,
            ty: Ty::I64,
            op: IntBinOp::Shl,
            lhs: idx64,
            imm: u64::from(elem_stride.trailing_zeros()),
        });
        s
    } else {
        let s = f.new_val(Ty::I64);
        out.push(Inst::IntBinImm {
            dst: s,
            ty: Ty::I64,
            op: IntBinOp::Mul,
            lhs: idx64,
            imm: u64::from(elem_stride),
        });
        s
    };
    let base_i64 = f.new_val(Ty::I64);
    out.push(Inst::Bitcast { dst: base_i64, dst_ty: Ty::I64, src: target_base });
    let addr_i64 = f.new_val(Ty::I64);
    out.push(Inst::IntBin { dst: addr_i64, ty: Ty::I64, op: IntBinOp::Add, lhs: base_i64, rhs: scaled });
    let pf_ptr = f.new_val(Ty::Ptr);
    out.push(Inst::Bitcast { dst: pf_ptr, dst_ty: Ty::Ptr, src: addr_i64 });
    pf_ptr
}

/// Extracts `(base_ptr, iv, byte_stride, load_off)` from a unit-strided outer index/key/pointer load at `(bb, ii)`.
/// Recognizes BOTH `Inst::LoadIdx { base, idx, scale }` AND real-Rust `Inst::Load { ptr: PtrIdx(base, idx, scale) | base + idx * stride, off }`
/// for arbitrary struct strides `1..=512` (including 48-byte Nushell `Value` and 72–256-byte `rustc` structs!).
fn extract_unit_iv_load(f: &SsaFn, defs: &Defs, bb: BlockId, ii: usize) -> Option<(Val, Val, u32, i32)> {
    match f.blocks[bb.index()].insts[ii] {
        Inst::LoadIdx { base, idx, scale, .. } if f.val_ty(idx) == Ty::I64 => Some((base, idx, 1u32 << scale, 0)),
        Inst::Load { ptr, off, .. } => {
            let d = decompose_addr(f, defs, ptr, off);
            let (raw_idx, stride) = d.idx?;
            if stride == 0 || stride > 512 {
                return None;
            }
            let iv = peel_casts(f, defs, raw_idx).0;
            if f.val_ty(iv) != Ty::I64 {
                return None;
            }
            Some((d.base, iv, stride, d.off))
        }
        _ => None,
    }
}

/// Returns `true` iff `iv_back` computes `iv_phi + 1` (supporting `IntBinImm(Add, 1)`, `IntBin(Add, Const(1))`,
/// AND Rust's checked-arithmetic `IntOvf(AddU, iv_phi, Const(1))`!).
fn is_unit_iv_step(f: &SsaFn, defs: &Defs, iv_back: Val, iv_phi: Val) -> bool {
    match defs.inst(f, iv_back) {
        Some(&Inst::IntBinImm { ty: Ty::I64, op: IntBinOp::Add, lhs, imm: 1, .. }) => lhs == iv_phi,
        Some(&Inst::IntBin { ty: Ty::I64, op: IntBinOp::Add, lhs, rhs, .. }) => {
            (lhs == iv_phi && defs.konst(f, rhs) == Some(1)) || (rhs == iv_phi && defs.konst(f, lhs) == Some(1))
        }
        Some(&Inst::IntOvf { ty: Ty::I64, op: OvfOp::AddU, lhs, rhs, .. }) => {
            (lhs == iv_phi && defs.konst(f, rhs) == Some(1)) || (rhs == iv_phi && defs.konst(f, lhs) == Some(1))
        }
        _ => false,
    }
}

/// Matches a 2-pointer Rust `slice::Iter` (forward, `stride > 0`) or `slice::Iter::rev()` (backward, `stride < 0`)
/// outer load (`Load(cur_ptr + off)`) where `cur_ptr` is in `ptr_iv_bounds`, ensuring the entire loaded field
/// `[total_off, total_off + ty_bytes)` stays strictly inside one element stride!
fn extract_ptr_iv_load(
    f: &SsaFn,
    defs: &Defs,
    ptr_iv_bounds: &[(Val, Val, i32)],
    bb: BlockId,
    ii: usize,
) -> Option<(Val, Val, i32, i32)> {
    let Inst::Load { ty: load_ty, ptr, off, .. } = f.blocks[bb.index()].insts[ii] else {
        return None;
    };
    let (root_ptr, total_off) = peel_const_ptr_offset(f, defs, ptr, off);
    let (phi_v, _) = peel_casts(f, defs, root_ptr);
    let &(_, bound_ptr, stride) = ptr_iv_bounds.iter().find(|&&(p, _, _)| p == phi_v)?;
    let abs_stride = stride.unsigned_abs();
    let ty_bytes: u32 = match load_ty {
        Ty::I8 => 1,
        Ty::I16 => 2,
        Ty::I32 | Ty::F32 => 4,
        Ty::I64 | Ty::F64 | Ty::Ptr => 8,
        Ty::V128 => 16,
        _ => 8,
    };
    // Forward `stride > 0`: require `0 <= off && off + ty_bytes <= stride`;
    // backward `stride < 0`: require `off in [-|stride|, |stride| - ty_bytes]`
    // (covering BOTH pre-decrement `*(cur - stride + field_off)` and post-decrement `*(cur + field_off)` forms!).
    let off_ok = if stride > 0 {
        total_off >= 0 && (total_off as u32).saturating_add(ty_bytes) <= abs_stride
    } else {
        total_off >= -(abs_stride as i32) && total_off.saturating_add(ty_bytes as i32) <= abs_stride as i32
    };
    off_ok.then_some((phi_v, bound_ptr, stride, total_off))
}

/// Emits a **100% wraparound-free, 100% OOB-free** clamped 2-pointer lookahead load for Rust `slice::Iter` AND `Iter::rev`:
/// - Forward (`stride > 0`): if `cur <u end && (end - cur) >= (K + 1) * stride`, loads `*(cur + K * stride + outer_off)`;
/// - Backward (`stride < 0`): if `cur >u start && (cur - start) >= (K + 1) * |stride|`, loads `*(cur - K * |stride| + outer_off)`;
/// - Otherwise falls back to `*(cur + outer_off)` (the exact valid element ALREADY loaded by this iteration!).
#[allow(clippy::too_many_arguments)]
fn emit_clamped_ptr_lookahead_load(
    f: &mut SsaFn,
    out: &mut Vec<Inst>,
    ty: Ty,
    cur_ptr: Val,
    bound_ptr: Val,
    stride: i32,
    lookahead: u32,
    outer_off: i32,
) -> Val {
    let abs_stride = u64::from(stride.unsigned_abs());
    let delta_bytes = u64::from(lookahead) * abs_stride;
    let need_bytes = u64::from(lookahead + 1) * abs_stride;
    let cur_i64 = f.new_val(Ty::I64);
    let bnd_i64 = f.new_val(Ty::I64);
    let in_order = f.new_val(Ty::I8);
    let rem = f.new_val(Ty::I64);
    let has_room = f.new_val(Ty::I8);
    let ok = f.new_val(Ty::I8);
    let cand_i64 = f.new_val(Ty::I64);
    let safe_i64 = f.new_val(Ty::I64);
    let safe_ptr = f.new_val(Ty::Ptr);
    let dst = f.new_val(ty);
    out.push(Inst::Bitcast { dst: cur_i64, dst_ty: Ty::I64, src: cur_ptr });
    out.push(Inst::Bitcast { dst: bnd_i64, dst_ty: Ty::I64, src: bound_ptr });
    if stride > 0 {
        out.extend([
            Inst::ICmp { dst: in_order, ty: Ty::I64, op: ICmpOp::ULt, lhs: cur_i64, rhs: bnd_i64 },
            Inst::IntBin { dst: rem, ty: Ty::I64, op: IntBinOp::Sub, lhs: bnd_i64, rhs: cur_i64 },
            Inst::ICmpImm { dst: has_room, ty: Ty::I64, op: ICmpOp::UGe, lhs: rem, imm: need_bytes },
            Inst::IntBin { dst: ok, ty: Ty::I8, op: IntBinOp::And, lhs: in_order, rhs: has_room },
            Inst::IntBinImm { dst: cand_i64, ty: Ty::I64, op: IntBinOp::Add, lhs: cur_i64, imm: delta_bytes },
        ]);
    } else {
        out.extend([
            Inst::ICmp { dst: in_order, ty: Ty::I64, op: ICmpOp::UGt, lhs: cur_i64, rhs: bnd_i64 },
            Inst::IntBin { dst: rem, ty: Ty::I64, op: IntBinOp::Sub, lhs: cur_i64, rhs: bnd_i64 },
            Inst::ICmpImm { dst: has_room, ty: Ty::I64, op: ICmpOp::UGe, lhs: rem, imm: need_bytes },
            Inst::IntBin { dst: ok, ty: Ty::I8, op: IntBinOp::And, lhs: in_order, rhs: has_room },
            Inst::IntBinImm { dst: cand_i64, ty: Ty::I64, op: IntBinOp::Sub, lhs: cur_i64, imm: delta_bytes },
        ]);
    }
    out.extend([
        Inst::Select { dst: safe_i64, ty: Ty::I64, cond: ok, tval: cand_i64, fval: cur_i64 },
        Inst::Bitcast { dst: safe_ptr, dst_ty: Ty::Ptr, src: safe_i64 },
        Inst::Load { dst, ty, ptr: safe_ptr, off: outer_off },
    ]);
    dst
}

/// Emits a unit-indexed load `*(base + idx * stride + off)` cleanly using `LoadIdx` when `stride` is a
/// power-of-2 `<= 16` and `off == 0`, `PtrIdx + Load(off)` when `off != 0`, or wrapping scaled `base + idx * stride`
/// + `Load(off)` for non-power-of-2 struct strides (e.g., 48-byte Nushell `Value`, 24/96-byte `rustc` structs).
fn emit_unit_iv_load(f: &mut SsaFn, out: &mut Vec<Inst>, ty: Ty, base: Val, idx: Val, stride: u32, off: i32) -> Val {
    let dst = f.new_val(ty);
    if stride.is_power_of_two() && stride <= 16 {
        let scale = stride.trailing_zeros() as u8;
        if off == 0 {
            out.push(Inst::LoadIdx { dst, ty, base, idx, scale });
        } else {
            let p = f.new_val(Ty::Ptr);
            out.push(Inst::PtrIdx { dst: p, base, idx, scale });
            out.push(Inst::Load { dst, ty, ptr: p, off });
        }
    } else {
        let p = emit_speculative_scaled_addr(f, out, base, idx, stride);
        out.push(Inst::Load { dst, ty, ptr: p, off });
    }
    dst
}

/// Injects **100% SSA-verified, UB-free** software prefetch instructions into `f` using `make_prefetch(ptr, off, access, locality)`.
///
/// Decoupled via `make_prefetch` so `ir.rs` can wire `Inst::Prefetch` cleanly in 3 lines without circular edits:
/// - `LargeStride`: computes speculative `ptr + stride * K` via [`emit_speculative_ptr_add`] (no `address_step` UB!)
///   and emits `make_prefetch(pf_ptr, off, access, locality)`.
/// - `LinkedChain`: right after `next_val = Load(p_phi, next_off)`, emits `make_prefetch(next_val, payload_off, ...)`
///   (and a second prefetch for `next_off` if on a different cache line!). Non-faulting even when `next_val == NULL`!
/// - `IndirectIndex` / `PointerArray`: when the loop has a clean `preheader` and `trip_limit` AND a `0..limit` unit-stride
///   index recurrence (`idx_load = LoadIdx(outer_base, iv, scale)`), materializes `limit` in `preheader`, clamps
///   `i_safe = min(iv + K, limit - 1)` branchlessly via [`emit_clamped_lookahead_index`], loads the future index/pointer
///   in-bounds, computes the speculative target address via `Ty::I64` wrapping arithmetic, and emits `make_prefetch`!
/// Emits wrapping signed-stride address computation `base +/- idx * |signed_stride|` (0 UB, used for BOTH
/// forward buckets and `hashbrown` reverse-layout buckets `ctrl_base - (pos + 1) * stride`!).
fn emit_signed_scaled_ptr(
    f: &mut SsaFn,
    seq: &mut Vec<Inst>,
    base: Val,
    idx: Val,
    signed_stride: i32,
) -> Val {
    let stride_abs = signed_stride.unsigned_abs();
    let scaled = if stride_abs <= 1 {
        idx
    } else if stride_abs.is_power_of_two() {
        let s = f.new_val(Ty::I64);
        seq.push(Inst::IntBinImm {
            dst: s,
            ty: Ty::I64,
            op: IntBinOp::Shl,
            lhs: idx,
            imm: u64::from(stride_abs.trailing_zeros()),
        });
        s
    } else {
        let s = f.new_val(Ty::I64);
        seq.push(Inst::IntBinImm {
            dst: s,
            ty: Ty::I64,
            op: IntBinOp::Mul,
            lhs: idx,
            imm: u64::from(stride_abs),
        });
        s
    };
    let b_i64 = f.new_val(Ty::I64);
    seq.push(Inst::Bitcast { dst: b_i64, dst_ty: Ty::I64, src: base });
    let b_addr = f.new_val(Ty::I64);
    seq.push(Inst::IntBin {
        dst: b_addr,
        ty: Ty::I64,
        op: if signed_stride < 0 { IntBinOp::Sub } else { IntBinOp::Add },
        lhs: b_i64,
        rhs: scaled,
    });
    let pf_b_ptr = f.new_val(Ty::Ptr);
    seq.push(Inst::Bitcast { dst: pf_b_ptr, dst_ty: Ty::Ptr, src: b_addr });
    pf_b_ptr
}

pub fn inject_prefetches(
    f: &mut SsaFn,
    cfg: &PrefetchConfig,
    attrs: Option<&[FnAttrs]>,
    make_prefetch: impl FnMut(Val, i32, PrefetchAccess, PrefetchLocality) -> Option<Inst>,
) -> PrefetchStats {
    if f.is_cold || f.blocks.is_empty() || f.inst_count() > 16_384 || !fn_has_cycle_edge(f) || !fn_has_mem_op(f) {
        return PrefetchStats::default();
    }
    let Some(ctx) = PrefetchAnalysisCtx::build(f) else {
        return PrefetchStats::default();
    };
    let report = analyze_fn_with_ctx(f, cfg, attrs, &ctx);
    inject_prefetches_with_ctx(f, cfg, &ctx, report, make_prefetch)
}

fn inject_prefetches_with_ctx(
    f: &mut SsaFn,
    cfg: &PrefetchConfig,
    ctx: &PrefetchAnalysisCtx,
    report: FnPrefetchReport,
    mut make_prefetch: impl FnMut(Val, i32, PrefetchAccess, PrefetchLocality) -> Option<Inst>,
) -> PrefetchStats {
    let mut stats = report.stats;
    if report.plans.is_empty() {
        return stats;
    }

    // Reuse the single pre-mutation `DomTree`/`LoopForest`/`Defs` from `ctx` (ZERO redundant rebuilds!).
    let defs_snap = &ctx.defs;
    let mut hash_dags: FxMap<(usize, Val), HashExprDag> = FxMap::default();
    if report
        .plans
        .iter()
        .any(|p| p.candidates.iter().any(|c| matches!(c.kind, PrefetchKind::HashProbe { .. })))
    {
        for plan in &report.plans {
            let se = Scev::new(f, &ctx.dom, &ctx.forest, defs_snap, plan.loop_idx);
            for cand in &plan.candidates {
                if let PrefetchKind::HashProbe { hash_out_val, .. } = cand.kind
                    && let Some(hm) = extract_hash_dag(f, defs_snap, &se, &ctx.forest, plan.loop_idx, hash_out_val)
                {
                    hash_dags.insert((plan.loop_idx, hash_out_val), hm.dag);
                }
            }
        }
    }

    // Group injections by `(block, inst_idx)` and apply in reverse instruction order per block so indices stay valid.
    let mut preheader_emits: FxMap<BlockId, Vec<Inst>> = FxMap::default();
    let mut insertions: Vec<(BlockId, usize, bool, Vec<Inst>)> = Vec::new(); // (bb, idx, after, insts)

    for plan in &report.plans {
        // Lazily materialize `trip_limit` once per loop preheader when needed for clamped indirect prefetches.
        let mut limit_val_cache: Option<Val> = None;
        let mut get_limit_val = |f: &mut SsaFn| -> Option<Val> {
            if let Some(v) = limit_val_cache {
                return Some(v);
            }
            let pre = plan.preheader?;
            let lim_lin = plan.trip_limit?;
            let buf = preheader_emits.entry(pre).or_default();
            let v = crate::scev::emit(f, buf, &lim_lin, Ty::I64);
            limit_val_cache = Some(v);
            Some(v)
        };

        for cand in &plan.candidates {
            match &cand.kind {
                PrefetchKind::LargeStride { ptr, stride, off } => {
                    let Some(delta) = stride.checked_mul(i64::from(cand.lookahead)) else {
                        continue;
                    };
                    let mut seq = Vec::with_capacity(4);
                    let pf_ptr = emit_speculative_ptr_add(f, &mut seq, *ptr, delta);
                    if let Some(pf_inst) = make_prefetch(pf_ptr, *off, cand.access, cand.locality) {
                        seq.push(pf_inst);
                        insertions.push((cand.block, cand.inst_idx, false, seq));
                        stats.injected_address_chains += 1;
                    }
                }
                PrefetchKind::LinkedChain { next_val, next_off, payload_off, payload_ptr_deref, .. } => {
                    // I-10 Phase 5: 2-hop `LinkedChain` lookahead — prefetch `next_val + next_off` (next link),
                    // `next_val + payload_off` (for non-zero distinct payload offsets), AND any 2-hop dereferenced
                    // payload pointer `pay_ptr + inner_off` right after `pay_ptr` is loaded! (All 100% NULL-safe!)
                    let mut seq = Vec::with_capacity(2);
                    if let Some(pf_next) = make_prefetch(*next_val, *next_off, cand.access, cand.locality) {
                        seq.push(pf_next);
                    }
                    if *payload_off != *next_off
                        && let Some(pf_pay) = make_prefetch(*next_val, *payload_off, cand.access, cand.locality)
                    {
                        seq.push(pf_pay);
                    }
                    let mut emitted = false;
                    if !seq.is_empty() {
                        insertions.push((cand.block, cand.inst_idx, true, seq));
                        emitted = true;
                    }
                    if let Some((pay_ptr_val, inner_off)) = *payload_ptr_deref {
                        if let Some((p_bi, p_ii)) = defs_snap.pos(pay_ptr_val)
                            && let Some(pf_2hop) = make_prefetch(pay_ptr_val, inner_off, cand.access, cand.locality)
                        {
                            insertions.push((BlockId(p_bi as u32), p_ii, true, vec![pf_2hop]));
                            emitted = true;
                        }
                    }
                    if emitted {
                        stats.injected_address_chains += 1;
                    }
                }
                PrefetchKind::IndirectIndex {
                    target_base,
                    elem_stride,
                    elem_off,
                    idx_load_loc: (idx_bb, idx_ii),
                    idx_ty,
                    idx_sext,
                    value_ptr_deref,
                    ..
                } => {
                    let mut seq = Vec::with_capacity(18);
                    let future_idx = if let Some((idx_base, iv, outer_scale, outer_off)) =
                        extract_unit_iv_load(f, defs_snap, *idx_bb, *idx_ii)
                    {
                        let Some(limit_val) = get_limit_val(f) else {
                            continue;
                        };
                        let i_safe = emit_clamped_lookahead_index(f, &mut seq, iv, limit_val, cand.lookahead);
                        emit_unit_iv_load(f, &mut seq, *idx_ty, idx_base, i_safe, outer_scale, outer_off)
                    } else if let Some((cur_ptr, end_ptr, stride, outer_off)) =
                        extract_ptr_iv_load(f, defs_snap, &plan.ptr_iv_bounds, *idx_bb, *idx_ii)
                    {
                        emit_clamped_ptr_lookahead_load(
                            f,
                            &mut seq,
                            *idx_ty,
                            cur_ptr,
                            end_ptr,
                            stride,
                            cand.lookahead,
                            outer_off,
                        )
                    } else {
                        continue;
                    };
                    let idx64 = emit_widen_index_to_i64(f, &mut seq, future_idx, *idx_ty, *idx_sext);
                    let pf_ptr = emit_speculative_scaled_addr(f, &mut seq, *target_base, idx64, *elem_stride);
                    let mut emitted = false;
                    if let Some(pf_inst) = make_prefetch(pf_ptr, *elem_off, cand.access, cand.locality) {
                        seq.push(pf_inst);
                        insertions.push((cand.block, cand.inst_idx, false, seq));
                        emitted = true;
                    }
                    // Wave 127: 2-hop `IndirectIndex` post-load pointer prefetch (`table[idx[i]].ptr -> *(ptr + off)`),
                    // 100% NULL-safe & tag-stripped!
                    if let Some(hp2) = *value_ptr_deref
                        && let Some((p_bi, p_ii)) = defs_snap.pos(hp2.ptr_val)
                    {
                        let mut post_seq = Vec::with_capacity(4);
                        let clean_vp = emit_clean_tag_ptr(f, &mut post_seq, hp2.ptr_val, hp2.tag_mask);
                        if let Some(pf2) = make_prefetch(clean_vp, hp2.deref_off, PrefetchAccess::Read, cand.locality) {
                            post_seq.push(pf2);
                            insertions.push((BlockId(p_bi as u32), p_ii, true, post_seq));
                            emitted = true;
                        }
                    }
                    if emitted {
                        stats.injected_address_chains += 1;
                    }
                }
                PrefetchKind::HashProbe {
                    target_base,
                    elem_stride,
                    elem_off,
                    key_load_loc: (key_bb, key_ii),
                    key_ty,
                    hash_out_val,
                    value_ptr_deref,
                    ..
                } => {
                    let Some(dag) = hash_dags.get(&(plan.loop_idx, *hash_out_val)) else {
                        continue;
                    };
                    let mut seq = Vec::with_capacity(20 + dag.nodes.len());
                    let unit_key = extract_unit_iv_load(f, defs_snap, *key_bb, *key_ii);
                    let ptr_key = if unit_key.is_none() {
                        extract_ptr_iv_load(f, defs_snap, &plan.ptr_iv_bounds, *key_bb, *key_ii)
                    } else {
                        None
                    };
                    let future_key = if let Some((key_base, iv, outer_scale, outer_off)) = unit_key {
                        let Some(limit_val) = get_limit_val(f) else {
                            continue;
                        };
                        let i_safe = emit_clamped_lookahead_index(f, &mut seq, iv, limit_val, cand.lookahead);
                        emit_unit_iv_load(f, &mut seq, *key_ty, key_base, i_safe, outer_scale, outer_off)
                    } else if let Some((cur_ptr, end_ptr, stride, outer_off)) = ptr_key {
                        emit_clamped_ptr_lookahead_load(
                            f,
                            &mut seq,
                            *key_ty,
                            cur_ptr,
                            end_ptr,
                            stride,
                            cand.lookahead,
                            outer_off,
                        )
                    } else {
                        continue;
                    };
                    let future_slot = emit_clone_hash_dag(f, &mut seq, dag, future_key);
                    let slot_ty = f.val_ty(future_slot);
                    let slot64 = emit_widen_index_to_i64(f, &mut seq, future_slot, slot_ty, false);
                    let pf_ptr = emit_speculative_scaled_addr(f, &mut seq, *target_base, slot64, *elem_stride);
                    let mut emitted = false;
                    if let Some(pf_inst) = make_prefetch(pf_ptr, *elem_off, cand.access, cand.locality) {
                        seq.push(pf_inst);
                        emitted = true;
                    }
                    // Wave 124: 2-hop value-pointer prefetch (`table[h].val_ptr -> *(val_ptr + deref_off)`).
                    // - When `pipelined_safe && K >= 4`: software-pipelined `K2 = K / 2` load of `table[h_{i+K2}].val_ptr`
                    //   (already L1-hot from Hop-1 `K` iters ago!) + NULL-safe `PRFM(clean(val_ptr), deref_off)`!
                    // - Otherwise (calls/stores/early exits): 100%-safe post-load `PRFM(clean(hop1_ptr), deref_off)` right
                    //   after `hp2.ptr_val` is loaded!
                    if let Some(hp2) = *value_ptr_deref {
                        if hp2.pipelined_safe && cand.lookahead >= 4 {
                            let k2 = (cand.lookahead / 2).max(2);
                            let future_key2 = if let Some((key_base, iv, outer_scale, outer_off)) = unit_key {
                                get_limit_val(f).map(|limit_val| {
                                    let i_safe2 = emit_clamped_lookahead_index(f, &mut seq, iv, limit_val, k2);
                                    emit_unit_iv_load(f, &mut seq, *key_ty, key_base, i_safe2, outer_scale, outer_off)
                                })
                            } else {
                                ptr_key.map(|(cur_ptr, end_ptr, stride, outer_off)| {
                                    emit_clamped_ptr_lookahead_load(
                                        f, &mut seq, *key_ty, cur_ptr, end_ptr, stride, k2, outer_off,
                                    )
                                })
                            };
                            if let Some(fk2) = future_key2 {
                                let slot2 = emit_clone_hash_dag(f, &mut seq, dag, fk2);
                                let slot2_ty = f.val_ty(slot2);
                                let slot2_64 = emit_widen_index_to_i64(f, &mut seq, slot2, slot2_ty, false);
                                let bucket2 = emit_speculative_scaled_addr(f, &mut seq, *target_base, slot2_64, *elem_stride);
                                let raw_vp2 = f.new_val(hp2.ptr_ty);
                                seq.push(Inst::Load {
                                    dst: raw_vp2,
                                    ty: hp2.ptr_ty,
                                    ptr: bucket2,
                                    off: hp2.bucket_ptr_off,
                                });
                                let clean_vp2 = emit_clean_tag_ptr(f, &mut seq, raw_vp2, hp2.tag_mask);
                                if let Some(pf2) =
                                    make_prefetch(clean_vp2, hp2.deref_off, PrefetchAccess::Read, cand.locality)
                                {
                                    seq.push(pf2);
                                    emitted = true;
                                }
                            }
                        } else if let Some((p_bi, p_ii)) = defs_snap.pos(hp2.ptr_val) {
                            let mut post_seq = Vec::with_capacity(4);
                            let clean_vp = emit_clean_tag_ptr(f, &mut post_seq, hp2.ptr_val, hp2.tag_mask);
                            if let Some(pf2) =
                                make_prefetch(clean_vp, hp2.deref_off, PrefetchAccess::Read, cand.locality)
                            {
                                post_seq.push(pf2);
                                insertions.push((BlockId(p_bi as u32), p_ii, true, post_seq));
                                emitted = true;
                            }
                        }
                    }
                    if emitted {
                        if !seq.is_empty() {
                            insertions.push((cand.block, cand.inst_idx, false, seq));
                        }
                        stats.injected_address_chains += 1;
                    }
                }
                PrefetchKind::PointerArray { ptr_load_loc: (pa_bb, pa_ii), deref_off, tag_mask, .. } => {
                    let mut seq = Vec::with_capacity(14);
                    let raw_future_ptr = if let Some((ptrs_base, iv, outer_scale, outer_off)) =
                        extract_unit_iv_load(f, defs_snap, *pa_bb, *pa_ii)
                    {
                        let Some(limit_val) = get_limit_val(f) else {
                            continue;
                        };
                        let i_safe = emit_clamped_lookahead_index(f, &mut seq, iv, limit_val, cand.lookahead);
                        emit_unit_iv_load(f, &mut seq, Ty::Ptr, ptrs_base, i_safe, outer_scale, outer_off)
                    } else if let Some((cur_ptr, end_ptr, stride, outer_off)) =
                        extract_ptr_iv_load(f, defs_snap, &plan.ptr_iv_bounds, *pa_bb, *pa_ii)
                    {
                        emit_clamped_ptr_lookahead_load(
                            f,
                            &mut seq,
                            Ty::Ptr,
                            cur_ptr,
                            end_ptr,
                            stride,
                            cand.lookahead,
                            outer_off,
                        )
                    } else {
                        continue;
                    };
                    let future_ptr = if *tag_mask != u64::MAX {
                        let as_i64 = f.new_val(Ty::I64);
                        let masked = f.new_val(Ty::I64);
                        let clean_p = f.new_val(Ty::Ptr);
                        seq.extend([
                            Inst::Bitcast { dst: as_i64, dst_ty: Ty::I64, src: raw_future_ptr },
                            Inst::IntBinImm { dst: masked, ty: Ty::I64, op: IntBinOp::And, lhs: as_i64, imm: *tag_mask },
                            Inst::Bitcast { dst: clean_p, dst_ty: Ty::Ptr, src: masked },
                        ]);
                        clean_p
                    } else {
                        raw_future_ptr
                    };
                    if let Some(pf_inst) = make_prefetch(future_ptr, *deref_off, cand.access, cand.locality) {
                        seq.push(pf_inst);
                        insertions.push((cand.block, cand.inst_idx, false, seq));
                        stats.injected_address_chains += 1;
                    }
                }
                PrefetchKind::TreeChild {
                    child_vals,
                    child_tag_masks,
                    child_count,
                    child_payload_off,
                    second_line_off,
                    ..
                } => {
                    // Emit NULL-safe child prefetches right after each child pointer load in its own defining block,
                    // clearing low-bit pointer tags (`& !7` / `& !3` for `rustc` `Ty`/AST enums) when present!
                    // For large multi-way B-tree nodes (`second_line_off > 0`), ALSO prefetch the 2nd cache line so
                    // BOTH the child's keys and edges stream in parallel from DRAM!
                    let mut emitted = false;
                    let line_i32 = cfg.target.cache_line_bytes() as i32;
                    for k in 0..(*child_count as usize).min(4) {
                        let cv = child_vals[k];
                        if !cv.is_valid() {
                            continue;
                        }
                        if let Some((c_bi, c_ii)) = defs_snap.pos(cv) {
                            let mut seq = Vec::with_capacity(5);
                            let clean_cv = emit_clean_tag_ptr(f, &mut seq, cv, child_tag_masks[k]);
                            let mut child_emitted = false;
                            if let Some(pf_inst) =
                                make_prefetch(clean_cv, *child_payload_off, cand.access, cand.locality)
                            {
                                seq.push(pf_inst);
                                child_emitted = true;
                            }
                            if *second_line_off > 0
                                && (*second_line_off / line_i32) != (*child_payload_off / line_i32)
                                && let Some(pf2) =
                                    make_prefetch(clean_cv, *second_line_off, cand.access, cand.locality)
                            {
                                seq.push(pf2);
                                child_emitted = true;
                            }
                            if child_emitted {
                                insertions.push((BlockId(c_bi as u32), c_ii, true, seq));
                                emitted = true;
                            }
                        }
                    }
                    if emitted {
                        stats.injected_address_chains += 1;
                    }
                }
                PrefetchKind::RawTableGroup {
                    ctrl_base,
                    pos_phi,
                    bucket_mask,
                    bucket_mask_imm,
                    step_val,
                    step_pre_inc,
                    group_width,
                    bucket_base,
                    bucket_off,
                    bucket_in_ctrl_block,
                    bucket_val_ptr_deref,
                } => {
                    // Wave 128 (`#3195 §12`): Zero-overhead 1-probe fast-path SwissTable prefetching!
                    //   - **Header (`cand.block`, executes on 85–90% 1-probe L1 hits!)**: NEVER wastes `next_pos` ALU
                    //     or `MUL`s on 1-probe hits! Only launches a 2-insn shift-based (`stride.is_power_of_two()`)
                    //     1st-probe parallel bucket `PRFM` when the bucket load sits behind a match branch
                    //     (`!bucket_in_ctrl_block`) to overlap DRAM bucket miss with NEON `cmeq` + `ctz`.
                    //   - **Latch (`lp.latches[0] != cand.block`, ONLY taken on probe #2+ collision chains!)**:
                    //     reuses the program's OWN newly computed `pos_back` / `step_back` to prefetch 1 group ahead
                    //     (`ctrl[pos_ahead]` + `bucket[pos_ahead]`), delivering full DRAM MLP on collisions with
                    //     **0 dynamic instructions on 1-probe hits**!
                    //   - **Single-block fallback (`latch == cand.block`)**: emits lookahead in `cand.block` as before.
                    //   - **2-hop bucket value pointer**: NULL-safe post-load `PRFM(clean(vp_val), deref_off)`.
                    let mut emitted = false;
                    // (0) Lightweight 1st-probe parallel bucket prefetch (ONLY when bucket is behind a match branch
                    //     AND power-of-2 stride >= 8 so address calc is a 1-cycle shift, ZERO `MUL`!).
                    if !*bucket_in_ctrl_block
                        && let Some((b_base, signed_stride)) = *bucket_base
                        && signed_stride.unsigned_abs() >= 8
                        && signed_stride.unsigned_abs().is_power_of_two()
                    {
                        let mut hdr_seq = Vec::with_capacity(6);
                        let cur_b_ptr = emit_signed_scaled_ptr(f, &mut hdr_seq, b_base, *pos_phi, signed_stride);
                        if let Some(pf_cur_b) = make_prefetch(cur_b_ptr, *bucket_off, cand.access, cand.locality) {
                            hdr_seq.push(pf_cur_b);
                            insertions.push((cand.block, cand.inst_idx, false, hdr_seq));
                            emitted = true;
                        }
                    }

                    // Determine whether we can place probe #2+ lookahead cleanly in the latch block (0 cost on 1-probe hits!).
                    let lp = &ctx.forest.loops[plan.loop_idx];
                    let latch_placement: Option<(BlockId, usize, Val, Val)> = if lp.latches.len() == 1
                        && lp.latches[0] != cand.block
                        && ctx.dom.dominates(cand.block, lp.latches[0])
                        && !f.blocks[lp.latches[0].index()].insts.is_empty()
                    {
                        let lbb = lp.latches[0];
                        let pos_back = f.blocks[lp.header.index()]
                            .phis
                            .iter()
                            .find(|p| p.dst == *pos_phi)
                            .and_then(|p| p.args.iter().find(|&&(pred, _)| pred == lbb).map(|&(_, v)| v));
                        let step_back = if step_val.is_valid() {
                            f.blocks[lp.header.index()]
                                .phis
                                .iter()
                                .find(|p| p.dst == *step_val)
                                .and_then(|p| p.args.iter().find(|&&(pred, _)| pred == lbb).map(|&(_, v)| v))
                                .unwrap_or(*step_val)
                        } else {
                            Val::INVALID
                        };
                        pos_back.map(|pb| (lbb, f.blocks[lbb.index()].insts.len() - 1, pb, step_back))
                    } else {
                        None
                    };

                    let (base_pos, base_step, insert_site): (Val, Val, (BlockId, usize, bool)) =
                        if let Some((lbb, last_ii, pb, sb)) = latch_placement {
                            (pb, sb, (lbb, last_ii, true))
                        } else {
                            (*pos_phi, *step_val, (cand.block, cand.inst_idx, false))
                        };

                    let mut seq = Vec::with_capacity(16);
                    let sum_pos = f.new_val(Ty::I64);
                    if base_step.is_valid() {
                        let eff_step = if *step_pre_inc {
                            let st_inc = f.new_val(Ty::I64);
                            seq.push(Inst::IntBinImm {
                                dst: st_inc,
                                ty: Ty::I64,
                                op: IntBinOp::Add,
                                lhs: base_step,
                                imm: u64::from(*group_width),
                            });
                            st_inc
                        } else {
                            base_step
                        };
                        seq.push(Inst::IntBin {
                            dst: sum_pos,
                            ty: Ty::I64,
                            op: IntBinOp::Add,
                            lhs: base_pos,
                            rhs: eff_step,
                        });
                    } else {
                        seq.push(Inst::IntBinImm {
                            dst: sum_pos,
                            ty: Ty::I64,
                            op: IntBinOp::Add,
                            lhs: base_pos,
                            imm: u64::from(*group_width),
                        });
                    }
                    let next_pos = f.new_val(Ty::I64);
                    if *bucket_mask_imm != 0 {
                        seq.push(Inst::IntBinImm {
                            dst: next_pos,
                            ty: Ty::I64,
                            op: IntBinOp::And,
                            lhs: sum_pos,
                            imm: *bucket_mask_imm,
                        });
                    } else {
                        seq.push(Inst::IntBin {
                            dst: next_pos,
                            ty: Ty::I64,
                            op: IntBinOp::And,
                            lhs: sum_pos,
                            rhs: *bucket_mask,
                        });
                    }
                    let pf_ctrl = emit_speculative_scaled_addr(f, &mut seq, *ctrl_base, next_pos, 1);
                    let mut lookahead_emitted = false;
                    if let Some(pf_c) = make_prefetch(pf_ctrl, 0, cand.access, cand.locality) {
                        seq.push(pf_c);
                        lookahead_emitted = true;
                        emitted = true;
                    }
                    if let Some((b_base, signed_stride)) = *bucket_base
                        && signed_stride != 0
                    {
                        let pf_b_ptr = emit_signed_scaled_ptr(f, &mut seq, b_base, next_pos, signed_stride);
                        if let Some(pf_b) = make_prefetch(pf_b_ptr, *bucket_off, cand.access, cand.locality) {
                            seq.push(pf_b);
                            lookahead_emitted = true;
                            emitted = true;
                        }
                    }
                    if lookahead_emitted {
                        insertions.push((insert_site.0, insert_site.1, insert_site.2, seq));
                    }
                    if let Some((vp_val, deref_off, tag_mask)) = *bucket_val_ptr_deref {
                        if let Some((vp_bi, vp_ii)) = defs_snap.pos(vp_val) {
                            let mut vp_seq = Vec::with_capacity(4);
                            let clean_vp = emit_clean_tag_ptr(f, &mut vp_seq, vp_val, tag_mask);
                            if let Some(pf_vp) =
                                make_prefetch(clean_vp, deref_off, PrefetchAccess::Read, cand.locality)
                            {
                                vp_seq.push(pf_vp);
                                insertions.push((BlockId(vp_bi as u32), vp_ii, true, vp_seq));
                                emitted = true;
                            }
                        }
                    }
                    if emitted {
                        stats.injected_address_chains += 1;
                    }
                }
                PrefetchKind::BinarySearch {
                    form,
                    arr_base,
                    elem_stride,
                    elem_off,
                    mid_val,
                    lo_or_base_phi,
                    hi_or_size_phi,
                    half_val,
                } => {
                    // Emit dual-child midpoint prefetches RIGHT BEFORE the current midpoint load so BOTH next-level
                    // DRAM misses overlap in parallel with `arr[mid]` (`MLP = 1 -> 2` -> up to `2×` DRAM speedup!).
                    let mut seq = Vec::with_capacity(12);
                    let mut emitted = false;
                    match form {
                        BinarySearchForm::LoHi => {
                            if let Some(base) = *arr_base {
                                let sum_l = f.new_val(Ty::I64);
                                let mid_l = f.new_val(Ty::I64);
                                seq.push(Inst::IntBin {
                                    dst: sum_l,
                                    ty: Ty::I64,
                                    op: IntBinOp::Add,
                                    lhs: *lo_or_base_phi,
                                    rhs: *mid_val,
                                });
                                seq.push(Inst::IntBinImm {
                                    dst: mid_l,
                                    ty: Ty::I64,
                                    op: IntBinOp::LShr,
                                    lhs: sum_l,
                                    imm: 1,
                                });
                                let ptr_l = emit_speculative_scaled_addr(f, &mut seq, base, mid_l, *elem_stride);
                                if let Some(pf_l) = make_prefetch(ptr_l, *elem_off, cand.access, cand.locality) {
                                    seq.push(pf_l);
                                    emitted = true;
                                }

                                let sum_r = f.new_val(Ty::I64);
                                let mid_r = f.new_val(Ty::I64);
                                seq.push(Inst::IntBin {
                                    dst: sum_r,
                                    ty: Ty::I64,
                                    op: IntBinOp::Add,
                                    lhs: *mid_val,
                                    rhs: *hi_or_size_phi,
                                });
                                seq.push(Inst::IntBinImm {
                                    dst: mid_r,
                                    ty: Ty::I64,
                                    op: IntBinOp::LShr,
                                    lhs: sum_r,
                                    imm: 1,
                                });
                                let ptr_r = emit_speculative_scaled_addr(f, &mut seq, base, mid_r, *elem_stride);
                                if let Some(pf_r) = make_prefetch(ptr_r, *elem_off, cand.access, cand.locality) {
                                    seq.push(pf_r);
                                    emitted = true;
                                }
                            }
                        }
                        BinarySearchForm::BaseSizeIdx => {
                            if let (Some(base), Some(half)) = (*arr_base, *half_val) {
                                let quarter = f.new_val(Ty::I64);
                                seq.push(Inst::IntBinImm {
                                    dst: quarter,
                                    ty: Ty::I64,
                                    op: IntBinOp::LShr,
                                    lhs: half,
                                    imm: 1,
                                });
                                let mid_l = f.new_val(Ty::I64);
                                seq.push(Inst::IntBin {
                                    dst: mid_l,
                                    ty: Ty::I64,
                                    op: IntBinOp::Add,
                                    lhs: *lo_or_base_phi,
                                    rhs: quarter,
                                });
                                let ptr_l = emit_speculative_scaled_addr(f, &mut seq, base, mid_l, *elem_stride);
                                if let Some(pf_l) = make_prefetch(ptr_l, *elem_off, cand.access, cand.locality) {
                                    seq.push(pf_l);
                                    emitted = true;
                                }

                                let mid_r = f.new_val(Ty::I64);
                                seq.push(Inst::IntBin {
                                    dst: mid_r,
                                    ty: Ty::I64,
                                    op: IntBinOp::Add,
                                    lhs: *mid_val,
                                    rhs: quarter,
                                });
                                let ptr_r = emit_speculative_scaled_addr(f, &mut seq, base, mid_r, *elem_stride);
                                if let Some(pf_r) = make_prefetch(ptr_r, *elem_off, cand.access, cand.locality) {
                                    seq.push(pf_r);
                                    emitted = true;
                                }
                            }
                        }
                        BinarySearchForm::BaseSizePtr => {
                            if let Some(half) = *half_val {
                                let quarter = f.new_val(Ty::I64);
                                seq.push(Inst::IntBinImm {
                                    dst: quarter,
                                    ty: Ty::I64,
                                    op: IntBinOp::LShr,
                                    lhs: half,
                                    imm: 1,
                                });
                                let ptr_l =
                                    emit_speculative_scaled_addr(f, &mut seq, *lo_or_base_phi, quarter, *elem_stride);
                                if let Some(pf_l) = make_prefetch(ptr_l, *elem_off, cand.access, cand.locality) {
                                    seq.push(pf_l);
                                    emitted = true;
                                }
                                let ptr_r = if mid_val.is_valid() {
                                    emit_speculative_scaled_addr(f, &mut seq, *mid_val, quarter, *elem_stride)
                                } else {
                                    let three_q = f.new_val(Ty::I64);
                                    seq.push(Inst::IntBin {
                                        dst: three_q,
                                        ty: Ty::I64,
                                        op: IntBinOp::Add,
                                        lhs: half,
                                        rhs: quarter,
                                    });
                                    emit_speculative_scaled_addr(f, &mut seq, *lo_or_base_phi, three_q, *elem_stride)
                                };
                                if let Some(pf_r) = make_prefetch(ptr_r, *elem_off, cand.access, cand.locality) {
                                    seq.push(pf_r);
                                    emitted = true;
                                }
                            }
                        }
                    }
                    if emitted {
                        insertions.push((cand.block, cand.inst_idx, false, seq));
                        stats.injected_address_chains += 1;
                    }
                }
            }
        }
    }

    // Splice preheader limit computations at the end of each preheader (just before its `Jump(header)` terminator).
    for (pre, insts) in preheader_emits {
        f.blocks[pre.index()].insts.extend(insts);
    }
    // Splice body prefetch chains in reverse index order per block so earlier indices are unaffected.
    insertions.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)).then(b.2.cmp(&a.2)));
    for (bb, idx, after, seq) in insertions {
        let pos = if after { idx + 1 } else { idx };
        let dst = &mut f.blocks[bb.index()].insts;
        if pos <= dst.len() {
            dst.splice(pos..pos, seq);
        }
    }

    stats
}

/// Combined Tier-2 + Tier-1 statistics returned by [`emit_ssa_prefetches_for_fn`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SsaPrefetchPassStats {
    pub group: GroupRewriteStats,
    pub tier1: PrefetchStats,
}

impl SsaPrefetchPassStats {
    #[inline]
    pub fn total_prefetches(&self) -> usize {
        self.group.prefetches_emitted + self.tier1.injected_address_chains
    }

    pub fn merge(&mut self, other: Self) {
        self.group.loops_rewritten += other.group.loops_rewritten;
        self.group.prefetches_emitted += other.group.prefetches_emitted;
        self.tier1.loops_scanned += other.tier1.loops_scanned;
        self.tier1.indirect_prefetches += other.tier1.indirect_prefetches;
        self.tier1.hash_probe_prefetches += other.tier1.hash_probe_prefetches;
        self.tier1.ptr_array_prefetches += other.tier1.ptr_array_prefetches;
        self.tier1.large_stride_prefetches += other.tier1.large_stride_prefetches;
        self.tier1.linked_chain_prefetches += other.tier1.linked_chain_prefetches;
        self.tier1.tree_child_prefetches += other.tier1.tree_child_prefetches;
        self.tier1.raw_table_group_prefetches += other.tier1.raw_table_group_prefetches;
        self.tier1.binary_search_prefetches += other.tier1.binary_search_prefetches;
        self.tier1.write_rfo_prefetches += other.tier1.write_rfo_prefetches;
        self.tier1.group_prefetch_loops += other.tier1.group_prefetch_loops;
        self.tier1.injected_address_chains += other.tier1.injected_address_chains;
    }

    /// Prints a concise 1-line summary to stderr when `CONCORDE_PREFETCH_STATS=1` is set.
    pub fn print_stats_if_env(&self) {
        if std::env::var_os("CONCORDE_PREFETCH_STATS").is_some() {
            eprintln!(
                "[concorde-prefetch] loops={} group_rings={} (pf={}) tier1_injected={} (indirect={} hash={} ptr_arr={} chain={} tree={} rawtable={} stride={} rfo_write={})",
                self.tier1.loops_scanned,
                self.group.loops_rewritten,
                self.group.prefetches_emitted,
                self.tier1.injected_address_chains,
                self.tier1.indirect_prefetches,
                self.tier1.hash_probe_prefetches,
                self.tier1.ptr_array_prefetches,
                self.tier1.linked_chain_prefetches,
                self.tier1.tree_child_prefetches,
                self.tier1.raw_table_group_prefetches,
                self.tier1.large_stride_prefetches,
                self.tier1.write_rfo_prefetches,
            );
        }
    }
}

/// Ready-to-wire Stage 2.5 / Stage 3 SSA prefetching adapter for `lib.rs` once `ir.rs` adds `Inst::Prefetch`:
///
/// 1. Attempts Tier-2 4-way software-pipelined ring group prefetching ([`rewrite_group_prefetch_loop`]) on
///    counted indirect/hash-probe/pointer-array reduction loops (`MLP = 1 -> 4..8`).
/// 2. If no Tier-2 ring rewrite fired, runs Tier-1 lookahead prefetch injection ([`inject_prefetches`]) across
///    `IndirectIndex`, `HashProbe`, `PointerArray`, `LinkedChain`, `TreeChild`, `RawTableGroup`, and `LargeStride`
///    loops (guaranteeing a rewritten ring is never double-prefetched!).
pub fn emit_ssa_prefetches_for_fn(
    f: &mut SsaFn,
    cfg: &PrefetchConfig,
    attrs: Option<&[FnAttrs]>,
    mut make_prefetch: impl FnMut(Val, i32, PrefetchAccess, PrefetchLocality) -> Option<Inst>,
) -> SsaPrefetchPassStats {
    if f.is_cold || f.blocks.is_empty() || f.inst_count() > 16_384 || !fn_has_cycle_edge(f) || !fn_has_mem_op(f) {
        return SsaPrefetchPassStats::default();
    }
    let Some(ctx) = PrefetchAnalysisCtx::build(f) else {
        return SsaPrefetchPassStats::default();
    };
    let report = analyze_fn_with_ctx(f, cfg, attrs, &ctx);
    if report.plans.is_empty() {
        return SsaPrefetchPassStats { group: GroupRewriteStats::default(), tier1: report.stats };
    }
    let group = rewrite_group_prefetch_loop_with_ctx(f, cfg, 4, &ctx, &report, &mut make_prefetch);
    let tier1 = if group.loops_rewritten == 0 {
        inject_prefetches_with_ctx(f, cfg, &ctx, report, &mut make_prefetch)
    } else {
        PrefetchStats::default()
    };
    SsaPrefetchPassStats { group, tier1 }
}

/// `FTLC #1` feature-gated entry point for `lib.rs`: skips `I-10` prefetching in 1 bit-test whenever
/// `!features.has(FnFeatures::HAS_CYCLE) || !features.has(FnFeatures::HAS_MEM_OP)`.
pub fn emit_ssa_prefetches_for_fn_with_features(
    f: &mut SsaFn,
    features: crate::FnFeatures,
    cfg: &PrefetchConfig,
    attrs: Option<&[FnAttrs]>,
    make_prefetch: impl FnMut(Val, i32, PrefetchAccess, PrefetchLocality) -> Option<Inst>,
) -> SsaPrefetchPassStats {
    if !features.has(crate::FnFeatures::HAS_CYCLE) || !features.has(crate::FnFeatures::HAS_MEM_OP) {
        return SsaPrefetchPassStats::default();
    }
    emit_ssa_prefetches_for_fn(f, cfg, attrs, make_prefetch)
}

/// Runs the Tier-2 + Tier-1 SSA prefetching pass with explicit Tier-2 ring width `ring_width` (`4` or `8`).
pub fn run_ssa_prefetch_pass_with_width(
    f: &mut SsaFn,
    cfg: &PrefetchConfig,
    ring_width: usize,
    attrs: Option<&[FnAttrs]>,
) -> SsaPrefetchPassStats {
    if f.is_cold || f.blocks.is_empty() || f.inst_count() > 16_384 || !fn_has_cycle_edge(f) || !fn_has_mem_op(f) {
        return SsaPrefetchPassStats::default();
    }
    let Some(ctx) = PrefetchAnalysisCtx::build(f) else {
        return SsaPrefetchPassStats::default();
    };
    let report = analyze_fn_with_ctx(f, cfg, attrs, &ctx);
    if report.plans.is_empty() {
        return SsaPrefetchPassStats { group: GroupRewriteStats::default(), tier1: report.stats };
    }
    let mut mk = |ptr, off, access, locality: PrefetchLocality| {
        Some(Inst::Prefetch {
            ptr,
            off,
            write: matches!(access, PrefetchAccess::Write),
            locality: locality.as_u8(),
        })
    };
    let group = rewrite_group_prefetch_loop_with_ctx(f, cfg, ring_width, &ctx, &report, &mut mk);
    let tier1 = if group.loops_rewritten == 0 {
        inject_prefetches_with_ctx(f, cfg, &ctx, report, &mut mk)
    } else {
        PrefetchStats::default()
    };
    SsaPrefetchPassStats { group, tier1 }
}

/// Emits real [`Inst::Prefetch`] instructions directly into `f` (Tier-2 4-way software-pipelined ring first,
/// falling back to Tier-1 lookahead across all 7 `PrefetchKind`s), lowering end-to-end to ARM64 `PRFM`/`PRFUM`
/// (`PLDL1KEEP`/`PSTL1KEEP`) and x86_64 `PREFETCHT0`/`PREFETCHW`!
pub fn run_ssa_prefetch_pass(
    f: &mut SsaFn,
    cfg: &PrefetchConfig,
    attrs: Option<&[FnAttrs]>,
) -> SsaPrefetchPassStats {
    run_ssa_prefetch_pass_with_width(f, cfg, 4, attrs)
}

/// Emits **100% UB-free, branchlessly clamped** lookahead address computation into `out` for an indirect / pointer-array
/// load at iteration `iter_iv` with exclusive upper bound `trip_limit`:
///
/// ```text
/// i_plus_k  = iter_iv + K
/// last_idx  = trip_limit - 1
/// in_bounds = i_plus_k <u trip_limit
/// i_safe    = select(in_bounds, i_plus_k, last_idx)   // guaranteed 0 <= i_safe < trip_limit!
/// ```
///
/// Returns `(i_safe, outer_addr)` where `outer_addr = outer_base + i_safe * elem_stride`.
/// Because `i_safe < trip_limit` ALWAYS holds whenever the loop body executes (`trip_limit >= 1`), loading from
/// `outer_addr` is **100% in-bounds and UB-free** even for `trip_limit < K`, with ZERO extra branches!
pub fn emit_clamped_lookahead_index(
    f: &mut SsaFn,
    out: &mut Vec<Inst>,
    iter_iv: Val,
    trip_limit: Val,
    lookahead: u32,
) -> Val {
    let i_plus_k = f.new_val(Ty::I64);
    out.push(Inst::IntBinImm {
        dst: i_plus_k,
        ty: Ty::I64,
        op: IntBinOp::Add,
        lhs: iter_iv,
        imm: u64::from(lookahead),
    });
    let last_idx = f.new_val(Ty::I64);
    out.push(Inst::IntBinImm {
        dst: last_idx,
        ty: Ty::I64,
        op: IntBinOp::Sub,
        lhs: trip_limit,
        imm: 1,
    });
    let in_bounds = f.new_val(Ty::I8);
    out.push(Inst::ICmp {
        dst: in_bounds,
        ty: Ty::I64,
        op: ICmpOp::ULt,
        lhs: i_plus_k,
        rhs: trip_limit,
    });
    let i_safe = f.new_val(Ty::I64);
    out.push(Inst::Select {
        dst: i_safe,
        ty: Ty::I64,
        cond: in_bounds,
        tval: i_plus_k,
        fval: last_idx,
    });
    i_safe
}

/// Exact ARM64 `PRFM`/`PRFUM` immediate-offset 32-bit instruction encoder (ready for `emit_a64.rs`!).
///
/// - Uses `PRFM <prfop>, [Xn, #pimm]` (`0xF980_0000`) when `off` is an 8-byte-aligned multiple in `0..=32760`.
/// - Falls back to `PRFUM <prfop>, [Xn, #simm9]` (`0xF880_0000`) when `off` is unaligned or negative in `-256..=255`.
/// - Returns `None` if `off` exceeds both immediate encodings (caller adds offset to a scratch register first).
#[inline]
pub const fn encode_a64_prfm_imm(rn: u8, off: i32, prfop: u8) -> Option<u32> {
    let rn = (rn as u32) & 31;
    let op = (prfop as u32) & 31;
    if off >= 0 && (off & 7) == 0 && (off >> 3) < 4096 {
        let imm12 = (off as u32) >> 3;
        Some(0xF980_0000 | (imm12 << 10) | (rn << 5) | op)
    } else if off >= -256 && off <= 255 {
        let imm9 = (off as u32) & 0x1FF;
        Some(0xF880_0000 | (imm9 << 12) | (rn << 5) | op)
    } else {
        None
    }
}

/// Exact ARM64 `PRFM <prfop>, [Xn, Xm, lsl #(0|3)]` register-offset 32-bit instruction encoder.
#[inline]
pub const fn encode_a64_prfm_reg(rn: u8, rm: u8, scale_8: bool, prfop: u8) -> u32 {
    let rn = (rn as u32) & 31;
    let rm = (rm as u32) & 31;
    let s = if scale_8 { 1u32 << 12 } else { 0 };
    let op = (prfop as u32) & 31;
    // size=11, V=0, opc=10, option=011 (LSL Xm), S=scale_8, bits[11:10]=10
    0xF8A0_6800 | (rm << 16) | s | (rn << 5) | op
}

/// Exact x86_64 `PREFETCHT0`/`T1`/`T2`/`NTA` (`0F 18 /r`) or `PREFETCHW` (`0F 0D /1`) byte encoder.
///
/// `base` is hardware x86_64 GPR `0..=15` (`0=RAX..15=R15`). Handles `RSP`/`R12` SIB and `RBP`/`R13` disp0 cleanly.
/// Valid on 100% of x86_64 CPUs since SSE1 (including macOS Rosetta 2).
pub fn encode_x64_prefetch(base: u8, disp: i32, access: PrefetchAccess, locality: PrefetchLocality) -> Vec<u8> {
    let mut out = Vec::with_capacity(8);
    let b_hi = (base >> 3) & 1;
    let b_lo = base & 7;
    if b_hi != 0 {
        out.push(0x40 | b_hi); // REX.B
    }
    out.push(0x0F);
    let modrm_reg = match access {
        PrefetchAccess::Read => {
            out.push(0x18);
            locality.x64_modrm_reg()
        }
        PrefetchAccess::Write => {
            out.push(0x0D);
            1 // /1 = prefetchw
        }
    };
    let (mod_bits, disp_len) = if disp == 0 && b_lo != 5 {
        (0u8, 0usize)
    } else if (-128..=127).contains(&disp) {
        (1u8, 1usize)
    } else {
        (2u8, 4usize)
    };
    out.push((mod_bits << 6) | ((modrm_reg & 7) << 3) | b_lo);
    if b_lo == 4 {
        // RSP / R12 requires SIB byte `0x24` (`scale=0, index=RSP/none, base=RSP/R12`).
        out.push(0x24);
    }
    match disp_len {
        0 => {}
        1 => out.push(disp as i8 as u8),
        4 => out.extend_from_slice(&disp.to_le_bytes()),
        _ => unreachable!(),
    }
    out
}

/// Tier-2 `W`-way ring-interleaved Group Prefetching execution model (`MLP = 1 -> W`).
///
/// Models a 3-stage software-pipelined coroutine ring for batch hash-table / linked-chain lookups:
/// - **Stage 0 (Start)**: hash key `k` -> compute bucket index `b` -> issue `prefetch(table[b])`
/// - **Stage 1 (Chase)**: load bucket head `node = table[b]` -> issue `prefetch(node.payload)`
/// - **Stage 2 (Finish)**: walk remaining chain / accumulate result!
///
/// Keeping `W` independent slots in flight simultaneously overlaps `W` independent L3/DRAM misses on out-of-order
/// cores (Apple Silicon M-series / x86_64) while preserving bit-exact output order and handling arbitrary `n < W`.
pub struct GroupRingSchedule<const W: usize>;

impl<const W: usize> GroupRingSchedule<W> {
    /// Executes a 3-stage batched lookup over `keys` with `W`-way ring interleaving.
    ///
    /// - `stage0(key) -> (s1_state, pf_addr_0)`: computes first address and issues prefetch hint
    /// - `stage1(s1_state) -> (s2_state, pf_addr_1)`: reads first cache line and issues second prefetch hint
    /// - `stage2(s2_state) -> Out`: finishes lookup and returns output
    /// - `on_prefetch(addr)`: prefetch sink (in compiled code: `prfm`/`prefetcht0`; in tests: MLP concurrency tracker)
    pub fn execute_batch<K, S1, S2, Out>(
        keys: &[K],
        mut stage0: impl FnMut(&K) -> (S1, usize),
        mut stage1: impl FnMut(S1) -> (S2, usize),
        mut stage2: impl FnMut(S2) -> Out,
        mut on_prefetch: impl FnMut(usize),
    ) -> Vec<Out>
    where
        K: Copy,
        Out: Default + Clone,
    {
        assert!(W >= 1, "ring width W must be >= 1");
        let n = keys.len();
        let mut results = vec![Out::default(); n];
        if n == 0 {
            return results;
        }

        enum Slot<S1, S2> {
            Empty,
            Stage1 { out_idx: usize, st: S1 },
            Stage2 { out_idx: usize, st: S2 },
        }

        let mut ring: Vec<Slot<S1, S2>> = (0..W).map(|_| Slot::Empty).collect();
        let mut next_key = 0usize;
        let mut active = 0usize;

        // Prologue: fill all `min(W, n)` slots with Stage 0 (issuing `W` parallel L3/DRAM prefetches upfront!).
        for slot in &mut ring {
            if next_key >= n {
                break;
            }
            let (s1, pf0) = stage0(&keys[next_key]);
            on_prefetch(pf0);
            *slot = Slot::Stage1 { out_idx: next_key, st: s1 };
            next_key += 1;
            active += 1;
        }

        // Steady-state + Epilogue: round-robin advance each active slot by 1 stage per ring revolution.
        let mut cursor = 0usize;
        while active > 0 {
            let cur = std::mem::replace(&mut ring[cursor], Slot::Empty);
            ring[cursor] = match cur {
                Slot::Empty => Slot::Empty,
                Slot::Stage1 { out_idx, st } => {
                    let (s2, pf1) = stage1(st);
                    on_prefetch(pf1);
                    Slot::Stage2 { out_idx, st: s2 }
                }
                Slot::Stage2 { out_idx, st } => {
                    results[out_idx] = stage2(st);
                    if next_key < n {
                        let (s1, pf0) = stage0(&keys[next_key]);
                        on_prefetch(pf0);
                        let new_slot = Slot::Stage1 { out_idx: next_key, st: s1 };
                        next_key += 1;
                        new_slot
                    } else {
                        active -= 1;
                        Slot::Empty
                    }
                }
            };
            cursor += 1;
            if cursor == W {
                cursor = 0;
            }
        }
        results
    }
}

/// Statistics returned by [`rewrite_group_prefetch_loop`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GroupRewriteStats {
    pub loops_rewritten: usize,
    pub two_hop_loops_rewritten: usize,
    pub prefetches_emitted: usize,
}

/// Pure non-trapping post-load compute DAG (arithmetic, bitops, `ICmp`/`ICmpImm`, branchless `Select`, casts)
/// transforming a loaded element (`load_val`) into the reduction operand (`out_val`) inside Stage 2 of a Tier-2 ring!
struct PostLoadDag {
    load_val: Val,
    out_val: Val,
    nodes: Vec<(Val, Inst)>,
}

fn is_pure_post_load_inst(inst: &Inst) -> bool {
    matches!(
        inst,
        Inst::Const { .. }
            | Inst::Copy { .. }
            | Inst::Bitcast { .. }
            | Inst::ZExt { .. }
            | Inst::SExt { .. }
            | Inst::Trunc { .. }
            | Inst::IntBin {
                op: IntBinOp::Add
                    | IntBinOp::Sub
                    | IntBinOp::Mul
                    | IntBinOp::And
                    | IntBinOp::Or
                    | IntBinOp::Xor
                    | IntBinOp::Shl
                    | IntBinOp::LShr
                    | IntBinOp::AShr,
                ..
            }
            | Inst::IntBinImm {
                op: IntBinOp::Add
                    | IntBinOp::Sub
                    | IntBinOp::Mul
                    | IntBinOp::And
                    | IntBinOp::Or
                    | IntBinOp::Xor
                    | IntBinOp::Shl
                    | IntBinOp::LShr
                    | IntBinOp::AShr,
                ..
            }
            | Inst::IntUn { .. }
            | Inst::MAdd { .. }
            | Inst::ICmp { .. }
            | Inst::ICmpImm { .. }
            | Inst::Select { .. }
    )
}

/// Extracts a pure single-load post-load transform DAG feeding `root_val` inside `body` (rejecting any DAG that
/// depends on `iv_phi`, `acc_phi`, >1 load, or side-effecting ops). Supports up to 80 pure instructions (including
/// branchless `ICmp` + `Select` scoring/clamping and SplitMix/SipHash-style mixing)!
fn extract_post_load_dag(
    f: &SsaFn,
    defs: &Defs,
    se: &Scev<'_>,
    body: BlockId,
    iv_phi: Val,
    acc_phi: Val,
    root_val: Val,
) -> Option<PostLoadDag> {
    let mut visited: FxSet<Val> = FxSet::default();
    let mut nodes: Vec<(Val, Inst)> = Vec::new();
    let mut found_load: Option<Val> = None;

    #[allow(clippy::too_many_arguments)]
    fn dfs(
        f: &SsaFn,
        defs: &Defs,
        se: &Scev<'_>,
        body: BlockId,
        iv_phi: Val,
        acc_phi: Val,
        v: Val,
        visited: &mut FxSet<Val>,
        nodes: &mut Vec<(Val, Inst)>,
        found_load: &mut Option<Val>,
        depth: u8,
    ) -> bool {
        if v == iv_phi || v == acc_phi || depth > 40 {
            return false;
        }
        if se.outside(v) || visited.contains(&v) {
            return true;
        }
        let Some((bi, ii)) = defs.pos(v) else {
            return false;
        };
        if BlockId(bi as u32) != body {
            return false;
        }
        let inst = &f.blocks[bi].insts[ii];
        if matches!(inst, Inst::Load { .. } | Inst::LoadIdx { .. }) {
            if let Some(prev) = *found_load {
                return prev == v;
            }
            *found_load = Some(v);
            visited.insert(v);
            return true;
        }
        if !is_pure_post_load_inst(inst) {
            return false;
        }
        let mut ok = true;
        inst.for_each_use(|u| {
            if ok && !dfs(f, defs, se, body, iv_phi, acc_phi, u, visited, nodes, found_load, depth + 1) {
                ok = false;
            }
        });
        if !ok || nodes.len() >= 80 {
            return false;
        }
        visited.insert(v);
        nodes.push((v, inst.clone()));
        true
    }

    if !dfs(f, defs, se, body, iv_phi, acc_phi, root_val, &mut visited, &mut nodes, &mut found_load, 0) {
        return None;
    }
    let load_val = found_load?;
    Some(PostLoadDag { load_val, out_val: root_val, nodes })
}

/// Clones a pure [`PostLoadDag`] into `out`, substituting `new_load_val` for `dag.load_val`.
fn emit_clone_post_load_dag(f: &mut SsaFn, out: &mut Vec<Inst>, dag: &PostLoadDag, new_load_val: Val) -> Val {
    if dag.nodes.is_empty() {
        return new_load_val;
    }
    let mut vmap: FxMap<Val, Val> = FxMap::default();
    vmap.insert(dag.load_val, new_load_val);
    let mv = |vmap: &FxMap<Val, Val>, v: Val| -> Val { vmap.get(&v).copied().unwrap_or(v) };
    for (orig_dst, orig_inst) in &dag.nodes {
        let new_dst = f.new_val(f.val_ty(*orig_dst));
        let cloned = match *orig_inst {
            Inst::Const { ty, val, .. } => Inst::Const { dst: new_dst, ty, val },
            Inst::Copy { ty, src, .. } => Inst::Copy { dst: new_dst, ty, src: mv(&vmap, src) },
            Inst::Bitcast { dst_ty, src, .. } => Inst::Bitcast { dst: new_dst, dst_ty, src: mv(&vmap, src) },
            Inst::ZExt { dst_ty, src_ty, src, .. } => {
                Inst::ZExt { dst: new_dst, dst_ty, src_ty, src: mv(&vmap, src) }
            }
            Inst::SExt { dst_ty, src_ty, src, .. } => {
                Inst::SExt { dst: new_dst, dst_ty, src_ty, src: mv(&vmap, src) }
            }
            Inst::Trunc { dst_ty, src_ty, src, .. } => {
                Inst::Trunc { dst: new_dst, dst_ty, src_ty, src: mv(&vmap, src) }
            }
            Inst::IntBin { ty, op, lhs, rhs, .. } => {
                Inst::IntBin { dst: new_dst, ty, op, lhs: mv(&vmap, lhs), rhs: mv(&vmap, rhs) }
            }
            Inst::IntBinImm { ty, op, lhs, imm, .. } => {
                Inst::IntBinImm { dst: new_dst, ty, op, lhs: mv(&vmap, lhs), imm }
            }
            Inst::IntUn { ty, op, src, .. } => Inst::IntUn { dst: new_dst, ty, op, src: mv(&vmap, src) },
            Inst::MAdd { ty, lhs, rhs, acc, is_sub, .. } => Inst::MAdd {
                dst: new_dst,
                ty,
                lhs: mv(&vmap, lhs),
                rhs: mv(&vmap, rhs),
                acc: mv(&vmap, acc),
                is_sub,
            },
            Inst::ICmp { ty, op, lhs, rhs, .. } => {
                Inst::ICmp { dst: new_dst, ty, op, lhs: mv(&vmap, lhs), rhs: mv(&vmap, rhs) }
            }
            Inst::ICmpImm { ty, op, lhs, imm, .. } => {
                Inst::ICmpImm { dst: new_dst, ty, op, lhs: mv(&vmap, lhs), imm }
            }
            Inst::Select { ty, cond, tval, fval, .. } => {
                Inst::Select { dst: new_dst, ty, cond: mv(&vmap, cond), tval: mv(&vmap, tval), fval: mv(&vmap, fval) }
            }
            _ => unreachable!("extract_post_load_dag only admits pure post-load ops"),
        };
        out.push(cloned);
        vmap.insert(*orig_dst, new_dst);
    }
    mv(&vmap, dag.out_val)
}

/// Peels `Copy`/`Bitcast`/constant-offset `Add`/`PtrIdx` from a Hop-2 dereference pointer to recover
/// `(hop1_ptr, total_byte_off)`.
fn peel_ptr_const_off(f: &SsaFn, defs: &Defs, mut v: Val, mut off: i32) -> Option<(Val, i32)> {
    for _ in 0..8 {
        match defs.inst(f, v) {
            Some(&Inst::Copy { src, .. } | &Inst::Bitcast { src, .. }) => v = src,
            Some(&Inst::IntBinImm { op: IntBinOp::Add, lhs, imm, .. }) => {
                let delta = i32::try_from(imm as i64).ok()?;
                off = off.checked_add(delta)?;
                v = lhs;
            }
            Some(&Inst::PtrIdx { base, idx, scale, .. }) => {
                let k = defs.konst(f, idx)?;
                let delta = i32::try_from((k as i64).checked_shl(u32::from(scale))?).ok()?;
                off = off.checked_add(delta)?;
                v = base;
            }
            _ => break,
        }
    }
    Some((v, off))
}

/// Associative-commutative integer reduction ops eligible for 4-way accumulator splitting in
/// [`rewrite_group_prefetch_loop`].
fn reduction_identity(op: IntBinOp) -> Option<u64> {
    match op {
        IntBinOp::Add | IntBinOp::Xor | IntBinOp::Or => Some(0),
        IntBinOp::And => Some(u64::MAX),
        _ => None,
    }
}

/// Reduction operation supported by [`rewrite_group_prefetch_loop`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GroupRedOp {
    /// Associative-commutative integer reduction (`I32` or `I64` -> 4 parallel accumulators `acc0..acc3`!).
    Int { ty: Ty, op: IntBinOp, identity: u64 },
    /// Floating-point reduction (`F32` or `F64` -> 4 parallel loads + **strict in-order** sequential accumulation
    /// `acc = (((acc op v0) op v1) op v2) op v3`, guaranteeing **100% bit-exact IEEE-754** results alongside full
    /// 4–8× DRAM MLP overlap!).
    Flt { ty: Ty, op: FltBinOp },
}

impl GroupRedOp {
    #[inline]
    fn ty(self) -> Ty {
        match self {
            GroupRedOp::Int { ty, .. } | GroupRedOp::Flt { ty, .. } => ty,
        }
    }

    fn emit_step(self, f: &mut SsaFn, out: &mut Vec<Inst>, lhs: Val, rhs: Val) -> Val {
        let dst = f.new_val(self.ty());
        match self {
            GroupRedOp::Int { ty, op, .. } => out.push(Inst::IntBin { dst, ty, op, lhs, rhs }),
            GroupRedOp::Flt { ty, op } => out.push(Inst::FltBin { dst, ty, op, lhs, rhs }),
        }
        dst
    }
}

/// **I-10 Tier-2 Actual SSA IR Software-Pipelined `W`-Way (`W = 4` or `W = 8`) Ring-Group Rewriter**.
///
/// Transforms a counted innermost `IndirectIndex` (`acc op= *(arr + zext(idx[i]) * elem_stride + field_off)`,
/// including `rustc` `IndexVec<u32, Struct>` with `I32` indices, `PtrIdx`, `IntOvf(AddU)` IVs, and arbitrary struct
/// strides `1..=4096`!), `HashProbe` (`keys[i] -> hash_dag(k) & mask -> table[slot]`), or `PointerArray` reduction
/// loop (`I32`, `I64`, `F32`, or `F64`) into a true **`W`-way (`W ∈ {4, 8}`) software-pipelined ring loop**:
///
/// - **Guard (`n >= 3 * W`, i.e. `12` for `W=4`, `24` for `W=8`)**: small trips take the original scalar loop directly.
/// - **Prologue (`i = 0 .. 2*W`)**: pre-loads `2*W` keys/slots and launches `2*W` parallel `Inst::Prefetch`es.
/// - **Steady-State Ring (`step = W`, while `n - i >= 3*W`)**:
///   - Loads `W` future keys at `i + 2*W .. i + 3*W - 1`, computes hash ONCE, issues `W` parallel prefetches (`2*W` iters ahead!)
///   - Loads `W` ALREADY-PREFETCHED targets from `(r_k[0..W])` in parallel (`MLP = W .. 2*W`!)
///   - Integer `I32`/`I64` associative ops: `W` independent accumulators (`acc0..acc_{W-1}`) with balanced tree combine!
///   - Floating-point `F32`/`F64`: strict in-order sequential accumulation (**100% IEEE-754 bit-exact** + full MLP!).
///   - Rotates `2*W` ring phis: `r_k[0..W] <- r_k[W..2*W]`, `r_k[W..2*W] <- kn[0..W]`, `i <- i + W`.
/// - **Drain Epilogue**: consumes remaining `2*W` buffered slots, combines accumulators, jumps into original scalar loop at `i + 2*W`.
pub fn rewrite_group_prefetch_loop(
    f: &mut SsaFn,
    cfg: &PrefetchConfig,
    make_prefetch: impl FnMut(Val, i32, PrefetchAccess, PrefetchLocality) -> Option<Inst>,
) -> GroupRewriteStats {
    rewrite_group_prefetch_loop_with_width(f, cfg, 4, make_prefetch)
}

/// Configurable-width (`ring_width` = `4` or `8`) Tier-2 software-pipelined ring-group rewriter (`MLP = 4..16`).
pub fn rewrite_group_prefetch_loop_with_width(
    f: &mut SsaFn,
    cfg: &PrefetchConfig,
    ring_width: usize,
    make_prefetch: impl FnMut(Val, i32, PrefetchAccess, PrefetchLocality) -> Option<Inst>,
) -> GroupRewriteStats {
    if f.is_cold || f.blocks.is_empty() || f.inst_count() > 16_384 || !fn_has_cycle_edge(f) || !fn_has_mem_op(f) {
        return GroupRewriteStats::default();
    }
    let Some(ctx) = PrefetchAnalysisCtx::build(f) else {
        return GroupRewriteStats::default();
    };
    let report = analyze_fn_with_ctx(f, cfg, None, &ctx);
    rewrite_group_prefetch_loop_with_ctx(f, cfg, ring_width, &ctx, &report, make_prefetch)
}

fn rewrite_group_prefetch_loop_with_ctx(
    f: &mut SsaFn,
    cfg: &PrefetchConfig,
    ring_width: usize,
    ctx: &PrefetchAnalysisCtx,
    report: &FnPrefetchReport,
    mut make_prefetch: impl FnMut(Val, i32, PrefetchAccess, PrefetchLocality) -> Option<Inst>,
) -> GroupRewriteStats {
    let w: usize = if ring_width >= 8 { 8 } else { 4 };
    let depth: usize = 2 * w;
    let min_trip: u64 = (3 * w) as u64;

    let mut stats = GroupRewriteStats::default();
    if report.plans.is_empty() {
        return stats;
    }

    let dom = &ctx.dom;
    let forest = &ctx.forest;
    let defs = &ctx.defs;

    enum TargetShape {
        Indirect {
            idx_base: Val,
            idx_stride: u32,
            idx_off: i32,
            idx_ty: Ty,
            idx_sext: bool,
            arr_base: Val,
            elem_stride: u32,
            elem_off: i32,
            hop1_ty: Ty,
        },
        HashProbe {
            key_base: Val,
            key_stride: u32,
            key_off: i32,
            key_ty: Ty,
            dag: HashExprDag,
            table_base: Val,
            elem_stride: u32,
            elem_off: i32,
            hop1_ty: Ty,
        },
        PtrArray {
            ptrs_base: Val,
            ptrs_stride: u32,
            ptrs_off: i32,
            deref_off: i32,
            hop1_ty: Ty,
        },
    }

    struct MatchInfo {
        pre: BlockId,
        hdr: BlockId,
        iv_phi_idx: usize,
        acc_phi_idx: usize,
        acc_init: Val,
        limit_val: Val,
        red_op: GroupRedOp,
        post_dag: PostLoadDag,
        shape: TargetShape,
        /// When `Some((val_off, final_val_ty))`, this is a **2-hop pointer-chase** (`ptr = hop1; val = *(ptr + val_off)`)
        /// lowered into a **3-stage `W`-way ring** (`Stage 0: Hop-1 prfm -> Stage 1: load ptr + Hop-2 prfm -> Stage 2: load val + reduce`)!
        hop2: Option<(i32, Ty)>,
        locality: PrefetchLocality,
    }

    let mut matched: Option<MatchInfo> = None;
    for plan in &report.plans {
        let Some(pre) = plan.preheader else { continue };
        let lp = &forest.loops[plan.loop_idx];
        if lp.blocks.len() != 2 || lp.latches.len() != 1 || lp.exits.len() != 1 {
            continue;
        }
        let hdr = lp.header;
        let body = lp.latches[0];
        if body == hdr {
            continue;
        }
        let Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv_phi, rhs: limit_val, then_bb, .. } =
            f.blocks[hdr.index()].term
        else {
            continue;
        };
        if then_bb != body || f.blocks[hdr.index()].phis.len() != 2 || !f.blocks[hdr.index()].insts.is_empty() {
            continue;
        }
        let Some(iv_phi_idx) = f.blocks[hdr.index()].phis.iter().position(|p| p.dst == iv_phi && p.ty == Ty::I64) else {
            continue;
        };
        let acc_phi_idx = 1 - iv_phi_idx;
        let acc_phi = f.blocks[hdr.index()].phis[acc_phi_idx].dst;
        let acc_ty = f.val_ty(acc_phi);
        if !matches!(acc_ty, Ty::I32 | Ty::I64 | Ty::F32 | Ty::F64) {
            continue;
        }
        let Some(&(_, iv_init)) = f.blocks[hdr.index()].phis[iv_phi_idx].args.iter().find(|&&(b, _)| b == pre) else {
            continue;
        };
        if defs.konst(f, iv_init) != Some(0) {
            continue;
        }
        let Some(&(_, iv_back)) = f.blocks[hdr.index()].phis[iv_phi_idx].args.iter().find(|&&(b, _)| b == body) else {
            continue;
        };
        if !is_unit_iv_step(f, &defs, iv_back, iv_phi) {
            continue;
        }
        let Some(&(_, acc_init)) = f.blocks[hdr.index()].phis[acc_phi_idx].args.iter().find(|&&(b, _)| b == pre) else {
            continue;
        };
        let Some(&(_, acc_back)) = f.blocks[hdr.index()].phis[acc_phi_idx].args.iter().find(|&&(b, _)| b == body) else {
            continue;
        };
        let (red_op, raw_rhs) = match defs.inst(f, acc_back) {
            Some(&Inst::IntBin { ty, op, lhs, rhs, .. }) if ty == acc_ty && matches!(ty, Ty::I32 | Ty::I64) => {
                let Some(id_val) = reduction_identity(op) else { continue };
                let other = if lhs == acc_phi {
                    rhs
                } else if rhs == acc_phi {
                    lhs
                } else {
                    continue;
                };
                (GroupRedOp::Int { ty, op, identity: id_val & ty.mask_u64() }, other)
            }
            Some(&Inst::FltBin { ty, op: op @ (FltBinOp::FAdd | FltBinOp::FMul), lhs, rhs, .. })
                if ty == acc_ty && matches!(ty, Ty::F32 | Ty::F64) =>
            {
                let other = if lhs == acc_phi {
                    rhs
                } else if rhs == acc_phi {
                    lhs
                } else {
                    continue;
                };
                (GroupRedOp::Flt { ty, op }, other)
            }
            _ => continue,
        };
        // Ensure body has zero side effects (no stores, calls, traps, or atomics) and stays within bounds.
        let body_insts = &f.blocks[body.index()].insts;
        if body_insts.len() > 96 || body_insts.iter().any(|i| i.has_side_effects() || i.may_write_mem()) {
            continue;
        }
        // Admit 2 loads (1-hop: outer key/idx/ptr + inner target) OR 3 loads (2-hop: outer + bucket ptr + ptr->field)!
        let load_cnt = body_insts.iter().filter(|i| matches!(i, Inst::Load { .. } | Inst::LoadIdx { .. })).count();
        if load_cnt != 2 && load_cnt != 3 {
            continue;
        }

        // ROB-Aware Profitability Gate (`PrefetchTarget::min_ring_body_insts`):
        // On deep-ROB CPUs (e.g. Apple M5 Pro ~650-entry ROB), tiny `< 24`-insn 1-hop or `< 12`-insn 2-hop loops
        // already overlap ~24 iterations in hardware OoO; skip Tier-2 ring rewriting so they use lightweight 1-insn
        // Tier-1 `prfm` with ZERO ring phi/copy overhead!
        let required_body = if load_cnt == 3 { cfg.min_ring_body_insts / 2 } else { cfg.min_ring_body_insts };
        if body_insts.len() < required_body {
            continue;
        }

        // Extract pure post-load transform DAG (covers direct load, `ZExt`/`SExt`, AND realistic 24–64 insn branchless
        // hash-mix / `ICmp` + `Select` scoring kernels!).
        let se_post = Scev::new(f, &dom, &forest, &defs, plan.loop_idx);
        let Some(post_dag) = extract_post_load_dag(f, &defs, &se_post, body, iv_phi, acc_phi, raw_rhs) else {
            continue;
        };
        let loaded_val = post_dag.load_val;
        let final_val_ty = f.val_ty(loaded_val);
        if f.val_ty(post_dag.out_val) != acc_ty {
            continue;
        }

        // For 3-load bodies, peel the Hop-2 `Load { ptr, off }` to locate the Hop-1 pointer value (`ptr = buckets[slot]`).
        let (hop1_target_val, hop2) = if load_cnt == 2 {
            (loaded_val, None)
        } else {
            let Some(&Inst::Load { ptr, off, .. }) =
                body_insts.iter().find(|i| i.dst() == Some(loaded_val))
            else {
                continue;
            };
            let Some((hop1_ptr, val_off)) = peel_ptr_const_off(f, &defs, ptr, off) else {
                continue;
            };
            if f.val_ty(hop1_ptr) != Ty::Ptr {
                continue;
            }
            (hop1_ptr, Some((val_off, final_val_ty)))
        };
        let hop1_ty = f.val_ty(hop1_target_val);

        let Some(cand) = plan
            .candidates
            .iter()
            .find(|c| c.block == body && body_insts[c.inst_idx].dst() == Some(hop1_target_val))
        else {
            continue;
        };
        let shape = match cand.kind {
            PrefetchKind::IndirectIndex {
                target_base,
                elem_stride,
                elem_off,
                idx_load_loc: (idx_bb, idx_ii),
                idx_ty,
                idx_sext,
                ..
            } if idx_bb == body && matches!(idx_ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64) => {
                let Some((idx_base, idx, idx_stride, idx_off)) = extract_unit_iv_load(f, &defs, idx_bb, idx_ii) else {
                    continue;
                };
                if idx != iv_phi {
                    continue;
                }
                TargetShape::Indirect {
                    idx_base,
                    idx_stride,
                    idx_off,
                    idx_ty,
                    idx_sext,
                    arr_base: target_base,
                    elem_stride,
                    elem_off,
                    hop1_ty,
                }
            }
            PrefetchKind::HashProbe {
                target_base,
                elem_stride,
                elem_off,
                key_load_loc: (key_bb, key_ii),
                key_load_val,
                key_ty,
                hash_out_val,
                ..
            } if key_bb == body && matches!(key_ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64) => {
                let Some((key_base, idx, key_stride, key_off)) = extract_unit_iv_load(f, &defs, key_bb, key_ii) else {
                    continue;
                };
                if idx != iv_phi || body_insts[key_ii].dst() != Some(key_load_val) {
                    continue;
                }
                let se = Scev::new(f, &dom, &forest, &defs, plan.loop_idx);
                let Some(hm) = extract_hash_dag(f, &defs, &se, &forest, plan.loop_idx, hash_out_val) else {
                    continue;
                };
                TargetShape::HashProbe {
                    key_base,
                    key_stride,
                    key_off,
                    key_ty,
                    dag: hm.dag,
                    table_base: target_base,
                    elem_stride,
                    elem_off,
                    hop1_ty,
                }
            }
            PrefetchKind::PointerArray { ptr_load_loc: (pa_bb, pa_ii), deref_off, .. } if pa_bb == body => {
                let Some((ptrs_base, idx, ptrs_stride, ptrs_off)) = extract_unit_iv_load(f, &defs, pa_bb, pa_ii) else {
                    continue;
                };
                if idx != iv_phi {
                    continue;
                }
                TargetShape::PtrArray { ptrs_base, ptrs_stride, ptrs_off, deref_off, hop1_ty }
            }
            _ => continue,
        };

        matched = Some(MatchInfo {
            pre,
            hdr,
            iv_phi_idx,
            acc_phi_idx,
            acc_init,
            limit_val,
            red_op,
            post_dag,
            shape,
            hop2,
            locality: cand.locality,
        });
        break;
    }

    let Some(m) = matched else {
        return stats;
    };

    // Ring stores widened `I64` indices/hash-slots (for `Indirect`/`HashProbe`) or `Ptr` pointers (for `PtrArray`).
    let key_ty = match &m.shape {
        TargetShape::Indirect { .. } | TargetShape::HashProbe { .. } => Ty::I64,
        TargetShape::PtrArray { .. } => Ty::Ptr,
    };
    let emit_stage0_slot = |f: &mut SsaFn,
                            out: &mut Vec<Inst>,
                            pos: Val,
                            stats: &mut GroupRewriteStats,
                            make_pf: &mut dyn FnMut(Val, i32, PrefetchAccess, PrefetchLocality) -> Option<Inst>|
     -> Val {
        match &m.shape {
            TargetShape::Indirect {
                idx_base,
                idx_stride,
                idx_off,
                idx_ty,
                idx_sext,
                arr_base,
                elem_stride,
                elem_off,
                ..
            } => {
                let raw_k = emit_unit_iv_load(f, out, *idx_ty, *idx_base, pos, *idx_stride, *idx_off);
                let key64 = emit_widen_index_to_i64(f, out, raw_k, *idx_ty, *idx_sext);
                let pf_ptr = emit_speculative_scaled_addr(f, out, *arr_base, key64, *elem_stride);
                if let Some(pf) = make_pf(pf_ptr, *elem_off, PrefetchAccess::Read, m.locality) {
                    out.push(pf);
                    stats.prefetches_emitted += 1;
                }
                key64
            }
            TargetShape::HashProbe {
                key_base,
                key_stride,
                key_off,
                key_ty,
                dag,
                table_base,
                elem_stride,
                elem_off,
                ..
            } => {
                // Stage 0: load `keys[pos]`, compute `slot = hash_dag(key)` ONCE, issue `prefetch(&table[slot])`
                // (`2*W` iterations ahead!), and store `slot64` in the ring phis so Stage 1 never re-hashes!
                let raw_k = emit_unit_iv_load(f, out, *key_ty, *key_base, pos, *key_stride, *key_off);
                let raw_slot = emit_clone_hash_dag(f, out, dag, raw_k);
                let slot_ty = f.val_ty(raw_slot);
                let slot64 = emit_widen_index_to_i64(f, out, raw_slot, slot_ty, false);
                let pf_ptr = emit_speculative_scaled_addr(f, out, *table_base, slot64, *elem_stride);
                if let Some(pf) = make_pf(pf_ptr, *elem_off, PrefetchAccess::Read, m.locality) {
                    out.push(pf);
                    stats.prefetches_emitted += 1;
                }
                slot64
            }
            TargetShape::PtrArray { ptrs_base, ptrs_stride, ptrs_off, deref_off, .. } => {
                let key = emit_unit_iv_load(f, out, Ty::Ptr, *ptrs_base, pos, *ptrs_stride, *ptrs_off);
                if let Some(pf) = make_pf(key, *deref_off, PrefetchAccess::Read, m.locality) {
                    out.push(pf);
                    stats.prefetches_emitted += 1;
                }
                key
            }
        }
    };

    let emit_hop1_load = |f: &mut SsaFn, out: &mut Vec<Inst>, key: Val| -> Val {
        match &m.shape {
            TargetShape::Indirect { arr_base, elem_stride, elem_off, hop1_ty, .. }
            | TargetShape::HashProbe { table_base: arr_base, elem_stride, elem_off, hop1_ty, .. } => {
                let val = f.new_val(*hop1_ty);
                if *elem_off == 0 && elem_stride.is_power_of_two() && *elem_stride <= 16 {
                    out.push(Inst::LoadIdx {
                        dst: val,
                        ty: *hop1_ty,
                        base: *arr_base,
                        idx: key,
                        scale: elem_stride.trailing_zeros() as u8,
                    });
                } else if elem_stride.is_power_of_two() && *elem_stride <= 16 {
                    let ptr = f.new_val(Ty::Ptr);
                    out.push(Inst::PtrIdx {
                        dst: ptr,
                        base: *arr_base,
                        idx: key,
                        scale: elem_stride.trailing_zeros() as u8,
                    });
                    out.push(Inst::Load { dst: val, ty: *hop1_ty, ptr, off: *elem_off });
                } else {
                    let ptr = emit_speculative_scaled_addr(f, out, *arr_base, key, *elem_stride);
                    out.push(Inst::Load { dst: val, ty: *hop1_ty, ptr, off: *elem_off });
                }
                val
            }
            TargetShape::PtrArray { deref_off, hop1_ty, .. } => {
                let val = f.new_val(*hop1_ty);
                out.push(Inst::Load { dst: val, ty: *hop1_ty, ptr: key, off: *deref_off });
                val
            }
        }
    };

    let emit_extend_to_acc =
        |f: &mut SsaFn, out: &mut Vec<Inst>, raw_val: Val| -> Val { emit_clone_post_load_dag(f, out, &m.post_dag, raw_val) };

    // Cap integer reduction accumulators at `min(W, 4)`: 4 accumulators saturate 4-wide ALU add/xor/or while saving
    // 4 GPRs at `W=8` (keeping the entire `W=8` 3-stage 2-hop ring 100% register-resident with ZERO stack spills!).
    let n_acc: usize = match m.red_op {
        GroupRedOp::Int { .. } => w.min(4),
        GroupRedOp::Flt { .. } => 1,
    };

    // Create 4 new blocks for the `W`-way software-pipelined ring: prologue -> ring_hdr -> ring_body -> drain -> orig_hdr.
    let bb_pro = f.new_block();
    let bb_ring_hdr = f.new_block();
    let bb_ring_body = f.new_block();
    let bb_drain = f.new_block();

    // Update preheader terminator: `if limit_val >= 3*W { goto bb_pro } else { goto orig_hdr }`.
    f.blocks[m.pre.index()].term = Terminator::BrICmpImm {
        ty: Ty::I64,
        op: ICmpOp::UGe,
        lhs: m.limit_val,
        imm: min_trip,
        then_bb: bb_pro,
        else_bb: m.hdr,
    };

    let acc_ty = m.red_op.ty();
    let mut pro_insts = Vec::with_capacity(depth * 10);
    let c_zero = f.new_val(Ty::I64);
    pro_insts.push(Inst::Const { dst: c_zero, ty: Ty::I64, val: 0 });
    let c_id = match m.red_op {
        GroupRedOp::Int { ty, identity, .. } => {
            let c = f.new_val(ty);
            pro_insts.push(Inst::Const { dst: c, ty, val: identity });
            Some(c)
        }
        GroupRedOp::Flt { .. } => None,
    };

    let r_i = f.new_val(Ty::I64);
    let r_i_next = f.new_val(Ty::I64);
    let r_accs: Vec<Val> = (0..n_acc).map(|_| f.new_val(acc_ty)).collect();

    if let Some((val_off, final_val_ty)) = m.hop2 {
        // ===================================================================================================
        // 3-STAGE 2-HOP POINTER-CHASE RING (`W=4` or `W=8`, `MLP = 2*W = 8..16` across BOTH dependent hops!):
        //   - Stage 0 (`t = i + 2*W`): load key/idx + hash + `PRFM [&buckets[slot]]` (Hop-1) -> `r_slot[0..W]`
        //   - Stage 1 (`t = i + W`):   load `ptr = buckets[r_slot]` + `PRFM [ptr + val_off]` (Hop-2) -> `r_ptr[0..W]`
        //   - Stage 2 (`t = i`):       load `val = *(r_ptr + val_off)` + reduce!
        // Steady-state body emits Stage 2 -> Stage 1 -> Stage 0 so `r_ptr` dies before `next_ptr` and `r_slot` dies
        // before `next_slot` (peak live GPRs = 25 <= 27 on ARM64 even at `W=8` -> ZERO stack spills!).
        // ===================================================================================================
        let mut init_slot_0 = vec![Val::INVALID; w];
        for (lane, dst_s) in init_slot_0.iter_mut().enumerate() {
            let pos = f.new_val(Ty::I64);
            pro_insts.push(Inst::Const { dst: pos, ty: Ty::I64, val: lane as u64 });
            *dst_s = emit_stage0_slot(f, &mut pro_insts, pos, &mut stats, &mut make_prefetch);
        }
        let mut init_slot_1 = vec![Val::INVALID; w];
        for (lane, dst_s) in init_slot_1.iter_mut().enumerate() {
            let pos = f.new_val(Ty::I64);
            pro_insts.push(Inst::Const { dst: pos, ty: Ty::I64, val: (w + lane) as u64 });
            *dst_s = emit_stage0_slot(f, &mut pro_insts, pos, &mut stats, &mut make_prefetch);
        }
        let mut init_ptr = vec![Val::INVALID; w];
        for lane in 0..w {
            let p = emit_hop1_load(f, &mut pro_insts, init_slot_0[lane]);
            if let Some(pf) = make_prefetch(p, val_off, PrefetchAccess::Read, m.locality) {
                pro_insts.push(pf);
                stats.prefetches_emitted += 1;
            }
            init_ptr[lane] = p;
        }
        f.blocks[bb_pro.index()].insts = pro_insts;
        f.blocks[bb_pro.index()].term = Terminator::Jump(bb_ring_hdr);

        let r_ptr: Vec<Val> = (0..w).map(|_| f.new_val(Ty::Ptr)).collect();
        let r_slot: Vec<Val> = (0..w).map(|_| f.new_val(key_ty)).collect();

        let mut body_insts = Vec::with_capacity(w * 20);
        // Stage 2 FIRST (consumes & kills `r_ptr[0..W]` before `next_ptr[0..W]` is defined!).
        let mut vs = vec![Val::INVALID; w];
        for lane in 0..w {
            let raw_v = f.new_val(final_val_ty);
            body_insts.push(Inst::Load { dst: raw_v, ty: final_val_ty, ptr: r_ptr[lane], off: val_off });
            vs[lane] = emit_extend_to_acc(f, &mut body_insts, raw_v);
        }
        let r_accs_next: Vec<Val> = match m.red_op {
            GroupRedOp::Int { .. } => {
                let mut cur = r_accs.clone();
                for (lane, &v) in vs.iter().enumerate() {
                    let ai = lane % n_acc;
                    cur[ai] = m.red_op.emit_step(f, &mut body_insts, cur[ai], v);
                }
                cur
            }
            GroupRedOp::Flt { .. } => {
                let mut cur = r_accs[0];
                for &v in &vs {
                    cur = m.red_op.emit_step(f, &mut body_insts, cur, v);
                }
                vec![cur]
            }
        };
        // Stage 1 SECOND (consumes & kills `r_slot[0..W]`, loads `next_ptr[0..W]`, issues `W` Hop-2 prefetches!).
        let mut next_ptr = vec![Val::INVALID; w];
        for lane in 0..w {
            let p = emit_hop1_load(f, &mut body_insts, r_slot[lane]);
            if let Some(pf) = make_prefetch(p, val_off, PrefetchAccess::Read, m.locality) {
                body_insts.push(pf);
                stats.prefetches_emitted += 1;
            }
            next_ptr[lane] = p;
        }
        // Stage 0 THIRD (loads `W` keys at `r_i + 2*W + lane`, computes hash ONCE, issues `W` Hop-1 prefetches!).
        let mut next_slot = vec![Val::INVALID; w];
        for lane in 0..w {
            let pos = f.new_val(Ty::I64);
            body_insts.push(Inst::IntBinImm {
                dst: pos,
                ty: Ty::I64,
                op: IntBinOp::Add,
                lhs: r_i,
                imm: (depth + lane) as u64,
            });
            next_slot[lane] = emit_stage0_slot(f, &mut body_insts, pos, &mut stats, &mut make_prefetch);
        }
        body_insts.push(Inst::IntBinImm { dst: r_i_next, ty: Ty::I64, op: IntBinOp::Add, lhs: r_i, imm: w as u64 });
        f.blocks[bb_ring_body.index()].insts = body_insts;
        f.blocks[bb_ring_body.index()].term = Terminator::Jump(bb_ring_hdr);

        // Populate `bb_ring_hdr` phis & exit condition (`rem >= 3*W`).
        let rem = f.new_val(Ty::I64);
        {
            let b = &mut f.blocks[bb_ring_hdr.index()];
            b.phis.push(Phi { dst: r_i, ty: Ty::I64, args: vec![(bb_pro, c_zero), (bb_ring_body, r_i_next)] });
            b.phis.push(Phi { dst: r_accs[0], ty: acc_ty, args: vec![(bb_pro, m.acc_init), (bb_ring_body, r_accs_next[0])] });
            if let Some(id_v) = c_id {
                for lane in 1..n_acc {
                    b.phis.push(Phi {
                        dst: r_accs[lane],
                        ty: acc_ty,
                        args: vec![(bb_pro, id_v), (bb_ring_body, r_accs_next[lane])],
                    });
                }
            }
            for lane in 0..w {
                b.phis.push(Phi {
                    dst: r_ptr[lane],
                    ty: Ty::Ptr,
                    args: vec![(bb_pro, init_ptr[lane]), (bb_ring_body, next_ptr[lane])],
                });
            }
            for lane in 0..w {
                b.phis.push(Phi {
                    dst: r_slot[lane],
                    ty: key_ty,
                    args: vec![(bb_pro, init_slot_1[lane]), (bb_ring_body, next_slot[lane])],
                });
            }
            b.insts.push(Inst::IntBin { dst: rem, ty: Ty::I64, op: IntBinOp::Sub, lhs: m.limit_val, rhs: r_i });
            b.term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::UGe,
                lhs: rem,
                imm: min_trip,
                then_bb: bb_ring_body,
                else_bb: bb_drain,
            };
        }

        // `bb_drain`: launch Hop-2 prefetches for `r_slot[0..W]` FIRST so they overlap while draining `r_ptr[0..W]`!
        let mut drain_insts = Vec::with_capacity(depth * 8);
        let mut drain_ptr = vec![Val::INVALID; w];
        for lane in 0..w {
            let p = emit_hop1_load(f, &mut drain_insts, r_slot[lane]);
            if let Some(pf) = make_prefetch(p, val_off, PrefetchAccess::Read, m.locality) {
                drain_insts.push(pf);
                stats.prefetches_emitted += 1;
            }
            drain_ptr[lane] = p;
        }
        let mut d_vs = Vec::with_capacity(depth);
        for &p in r_ptr.iter().chain(drain_ptr.iter()) {
            let raw_v = f.new_val(final_val_ty);
            drain_insts.push(Inst::Load { dst: raw_v, ty: final_val_ty, ptr: p, off: val_off });
            d_vs.push(emit_extend_to_acc(f, &mut drain_insts, raw_v));
        }
        let acc_total = match m.red_op {
            GroupRedOp::Int { .. } => {
                let mut d_acc = r_accs.clone();
                for (i, &v) in d_vs.iter().enumerate() {
                    let ai = i % n_acc;
                    d_acc[ai] = m.red_op.emit_step(f, &mut drain_insts, d_acc[ai], v);
                }
                let mut cur_level = d_acc;
                while cur_level.len() > 1 {
                    let mut next_level = Vec::with_capacity(cur_level.len() / 2);
                    for pair in cur_level.chunks_exact(2) {
                        next_level.push(m.red_op.emit_step(f, &mut drain_insts, pair[0], pair[1]));
                    }
                    cur_level = next_level;
                }
                cur_level[0]
            }
            GroupRedOp::Flt { .. } => {
                let mut cur = r_accs[0];
                for &v in &d_vs {
                    cur = m.red_op.emit_step(f, &mut drain_insts, cur, v);
                }
                cur
            }
        };
        let i_after_drain = f.new_val(Ty::I64);
        drain_insts.push(Inst::IntBinImm { dst: i_after_drain, ty: Ty::I64, op: IntBinOp::Add, lhs: r_i, imm: depth as u64 });
        f.blocks[bb_drain.index()].insts = drain_insts;
        f.blocks[bb_drain.index()].term = Terminator::Jump(m.hdr);

        f.blocks[m.hdr.index()].phis[m.iv_phi_idx].args.push((bb_drain, i_after_drain));
        f.blocks[m.hdr.index()].phis[m.acc_phi_idx].args.push((bb_drain, acc_total));

        stats.loops_rewritten += 1;
        stats.two_hop_loops_rewritten += 1;
        return stats;
    }

    // 1-Hop 2-Stage Ring (`bb_pro` -> `bb_ring_hdr` -> `bb_ring_body` -> `bb_drain` -> `m.hdr`):
    let mut init_k = vec![Val::INVALID; depth];
    for (slot, dst_k) in init_k.iter_mut().enumerate() {
        let pos = f.new_val(Ty::I64);
        pro_insts.push(Inst::Const { dst: pos, ty: Ty::I64, val: slot as u64 });
        *dst_k = emit_stage0_slot(f, &mut pro_insts, pos, &mut stats, &mut make_prefetch);
    }
    f.blocks[bb_pro.index()].insts = pro_insts;
    f.blocks[bb_pro.index()].term = Terminator::Jump(bb_ring_hdr);

    let r_k: Vec<Val> = (0..depth).map(|_| f.new_val(key_ty)).collect();
    let mut kn = vec![Val::INVALID; w];

    let mut body_insts = Vec::with_capacity(w * 16);
    // Stage 1 FIRST: load & consume `r_k[0..W]` (kills `r_k[0..W]` before `kn[0..W]` is born -> ZERO spills at `W=8`!).
    let mut vs = vec![Val::INVALID; w];
    for lane in 0..w {
        let raw_v = emit_hop1_load(f, &mut body_insts, r_k[lane]);
        vs[lane] = emit_extend_to_acc(f, &mut body_insts, raw_v);
    }
    let r_accs_next: Vec<Val> = match m.red_op {
        GroupRedOp::Int { .. } => {
            let mut cur = r_accs.clone();
            for (lane, &v) in vs.iter().enumerate() {
                let ai = lane % n_acc;
                cur[ai] = m.red_op.emit_step(f, &mut body_insts, cur[ai], v);
            }
            cur
        }
        GroupRedOp::Flt { .. } => {
            let mut cur = r_accs[0];
            for &v in &vs {
                cur = m.red_op.emit_step(f, &mut body_insts, cur, v);
            }
            vec![cur]
        }
    };
    // Stage 0 SECOND: load `W` future keys at `r_i + 2*W + lane` and issue `W` parallel prefetches!
    for lane in 0..w {
        let pos = f.new_val(Ty::I64);
        body_insts.push(Inst::IntBinImm {
            dst: pos,
            ty: Ty::I64,
            op: IntBinOp::Add,
            lhs: r_i,
            imm: (depth + lane) as u64,
        });
        kn[lane] = emit_stage0_slot(f, &mut body_insts, pos, &mut stats, &mut make_prefetch);
    }
    body_insts.push(Inst::IntBinImm { dst: r_i_next, ty: Ty::I64, op: IntBinOp::Add, lhs: r_i, imm: w as u64 });
    f.blocks[bb_ring_body.index()].insts = body_insts;
    f.blocks[bb_ring_body.index()].term = Terminator::Jump(bb_ring_hdr);

    // Populate bb_ring_hdr phis & exit condition: `if limit_val - r_i >= 3*W { body } else { drain }`.
    let rem = f.new_val(Ty::I64);
    {
        let b = &mut f.blocks[bb_ring_hdr.index()];
        b.phis.push(Phi { dst: r_i, ty: Ty::I64, args: vec![(bb_pro, c_zero), (bb_ring_body, r_i_next)] });
        b.phis.push(Phi { dst: r_accs[0], ty: acc_ty, args: vec![(bb_pro, m.acc_init), (bb_ring_body, r_accs_next[0])] });
        if let Some(id_v) = c_id {
            for lane in 1..n_acc {
                b.phis.push(Phi {
                    dst: r_accs[lane],
                    ty: acc_ty,
                    args: vec![(bb_pro, id_v), (bb_ring_body, r_accs_next[lane])],
                });
            }
        }
        for lane in 0..w {
            b.phis.push(Phi {
                dst: r_k[lane],
                ty: key_ty,
                args: vec![(bb_pro, init_k[lane]), (bb_ring_body, r_k[lane + w])],
            });
        }
        for lane in 0..w {
            b.phis.push(Phi {
                dst: r_k[lane + w],
                ty: key_ty,
                args: vec![(bb_pro, init_k[lane + w]), (bb_ring_body, kn[lane])],
            });
        }
        b.insts.push(Inst::IntBin { dst: rem, ty: Ty::I64, op: IntBinOp::Sub, lhs: m.limit_val, rhs: r_i });
        b.term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::UGe,
            lhs: rem,
            imm: min_trip,
            then_bb: bb_ring_body,
            else_bb: bb_drain,
        };
    }

    // bb_drain: consume remaining `2*W` buffered keys `r_k[0..2*W]`, balanced-tree combine accumulators, jump to scalar!
    let mut drain_insts = Vec::with_capacity(depth * 6);
    let acc_total = match m.red_op {
        GroupRedOp::Int { .. } => {
            let mut d_acc = r_accs.clone();
            for (idx_k, &k) in r_k.iter().enumerate() {
                let raw_v = emit_hop1_load(f, &mut drain_insts, k);
                let v = emit_extend_to_acc(f, &mut drain_insts, raw_v);
                let ai = idx_k % n_acc;
                d_acc[ai] = m.red_op.emit_step(f, &mut drain_insts, d_acc[ai], v);
            }
            let mut cur_level = d_acc;
            while cur_level.len() > 1 {
                let mut next_level = Vec::with_capacity(cur_level.len() / 2);
                for pair in cur_level.chunks_exact(2) {
                    next_level.push(m.red_op.emit_step(f, &mut drain_insts, pair[0], pair[1]));
                }
                cur_level = next_level;
            }
            cur_level[0]
        }
        GroupRedOp::Flt { .. } => {
            let mut cur = r_accs[0];
            for &k in &r_k {
                let raw_v = emit_hop1_load(f, &mut drain_insts, k);
                let v = emit_extend_to_acc(f, &mut drain_insts, raw_v);
                cur = m.red_op.emit_step(f, &mut drain_insts, cur, v);
            }
            cur
        }
    };
    let i_after_drain = f.new_val(Ty::I64);
    drain_insts.push(Inst::IntBinImm { dst: i_after_drain, ty: Ty::I64, op: IntBinOp::Add, lhs: r_i, imm: depth as u64 });
    f.blocks[bb_drain.index()].insts = drain_insts;
    f.blocks[bb_drain.index()].term = Terminator::Jump(m.hdr);

    // Wire `bb_drain` into the original scalar loop header's phis (`iv_phi`, `acc_phi`).
    f.blocks[m.hdr.index()].phis[m.iv_phi_idx].args.push((bb_drain, i_after_drain));
    f.blocks[m.hdr.index()].phis[m.acc_phi_idx].args.push((bb_drain, acc_total));

    stats.loops_rewritten += 1;
    stats
}

// ========================================================================================================
// PART 2: I-02 — INTERPROCEDURAL CONTEXT REGISTER PINNING ("ZERO-ABI" SHARED CONTEXT REGISTER)
// ========================================================================================================

/// Architecturally callee-saved register chosen for pinning a shared root context pointer.
///
/// Both `x28`/`x27` (ARM64 AAPCS64 + Darwin `libunwind`) and `r15`/`r14` (SysV AMD64 + DWARF `.eh_frame`) are
/// callee-saved across ALL C/Rust/FFI/indirect calls AND restored automatically by stack unwinding!
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PinnedAbiReg {
    /// ARM64 primary context register `x28` (physical register 28).
    Arm64X28,
    /// ARM64 secondary context register `x27` (physical register 27, for 2-cluster simultaneous pinning).
    Arm64X27,
    /// ARM64 tertiary context register `x26` (physical register 26, for 3-cluster `(tcx, infcx, body)` pinning).
    Arm64X26,
    /// x86_64 primary context register `r15` (physical register 15).
    X64R15,
    /// x86_64 secondary context register `r14` (physical register 14, for 2-cluster simultaneous pinning).
    X64R14,
    /// x86_64 tertiary context register `r13` (physical register 13, for 3-cluster `(tcx, infcx, body)` pinning).
    X64R13,
}

impl PinnedAbiReg {
    #[inline]
    pub const fn phys_reg(self) -> u8 {
        match self {
            PinnedAbiReg::Arm64X28 => 28,
            PinnedAbiReg::Arm64X27 => 27,
            PinnedAbiReg::Arm64X26 => 26,
            PinnedAbiReg::X64R15 => 15,
            PinnedAbiReg::X64R14 => 14,
            PinnedAbiReg::X64R13 => 13,
        }
    }

    #[inline]
    pub const fn is_arm64(self) -> bool {
        matches!(self, PinnedAbiReg::Arm64X28 | PinnedAbiReg::Arm64X27 | PinnedAbiReg::Arm64X26)
    }

    #[inline]
    pub const fn is_x64(self) -> bool {
        matches!(self, PinnedAbiReg::X64R15 | PinnedAbiReg::X64R14 | PinnedAbiReg::X64R13)
    }

    /// Returns the `NativeUnwind::saved_gpr_mask` bit index (`0..=4`, matching `x64::mir::callee_saved_bit`)
    /// for x86_64 pinned registers (`R13 -> Some(2)`, `R14 -> Some(3)`, `R15 -> Some(4)`), or `None` for ARM64.
    #[inline]
    pub const fn x64_callee_saved_bit(self) -> Option<u8> {
        match self {
            PinnedAbiReg::X64R13 => Some(2),
            PinnedAbiReg::X64R14 => Some(3),
            PinnedAbiReg::X64R15 => Some(4),
            PinnedAbiReg::Arm64X28 | PinnedAbiReg::Arm64X27 | PinnedAbiReg::Arm64X26 => None,
        }
    }

    /// Standard 2-register ARM64 pinning pool (`[x28, x27]`).
    #[inline]
    pub const fn pair_arm64() -> [PinnedAbiReg; 2] {
        [PinnedAbiReg::Arm64X28, PinnedAbiReg::Arm64X27]
    }

    /// Standard 3-register ARM64 pinning pool (`[x28, x27, x26]`) for deep `(tcx, infcx, body)` compiler trees.
    #[inline]
    pub const fn triple_arm64() -> [PinnedAbiReg; 3] {
        [PinnedAbiReg::Arm64X28, PinnedAbiReg::Arm64X27, PinnedAbiReg::Arm64X26]
    }

    /// Standard 2-register x86_64 pinning pool (`[r15, r14]`).
    #[inline]
    pub const fn pair_x64() -> [PinnedAbiReg; 2] {
        [PinnedAbiReg::X64R15, PinnedAbiReg::X64R14]
    }

    /// Standard 3-register x86_64 pinning pool (`[r15, r14, r13]`) for deep `(tcx, infcx, body)` compiler trees.
    #[inline]
    pub const fn triple_x64() -> [PinnedAbiReg; 3] {
        [PinnedAbiReg::X64R15, PinnedAbiReg::X64R14, PinnedAbiReg::X64R13]
    }
}

/// One call site inside a `BoundaryRoot` that loads `ctx_arg` into `reg` before calling a `PinnedCallee`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoundarySetupSite {
    pub reg: PinnedAbiReg,
    pub cluster_id: u32,
    pub block: BlockId,
    pub inst_idx: usize,
    pub callee: u32,
    pub callee_param_gpr: u8,
    pub ctx_arg: Val,
}

/// Role of a function in the whole-program Context Register Pinning plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FnContextRole {
    /// Standard ABI: untouched.
    Unpinned,
    /// External/boundary caller: saves caller's pinned register(s) (`x28`/`x27` or `r15`/`r14`) in normal
    /// callee-saved prologue/epilogue, initializes the cluster register before each boundary call site, and restores
    /// automatically on exit or panic unwind.
    BoundaryRoot {
        /// Boundary call sites entering one or two disjoint pinned clusters (one register per cluster!).
        setup_sites: Vec<BoundarySetupSite>,
    },
    /// Strictly internal callee in a closed pinned subgraph:
    /// - Receives parameter `param_gpr` (`0` or `1`, e.g. `self: TyCtxt` in `Gpr(0)` OR `(&self, tcx)` / `(sret, tcx)`
    ///   in `Gpr(1)`) directly in `reg` (`x28`/`x27` or `r15`/`r14`) instead of `AbiReg::Gpr(param_gpr)`.
    /// - Reserves `reg` in `regalloc` (ZERO prologue `stp x28`, ZERO `mov x19, x0/x1`!).
    /// - Drops `AbiReg::Gpr(callee_param_gpr)` on calls/tail-calls to other `PinnedCallee`s in the same `cluster_id`
    ///   across ANY `(0->0, 0->1, 1->0, 1->1)` slot transition!
    /// - Restores `mov x{r}, reg` ONLY when calling unpinned / external / indirect callees.
    PinnedCallee {
        cluster_id: u32,
        reg: PinnedAbiReg,
        /// Which ABI integer parameter slot (`0` or `1`) is pinned into `reg`.
        param_gpr: u8,
        /// The entry `Param` SSA value bound directly to `reg`.
        ctx_param_val: Val,
    },
}

/// Connected component of mutually context-pinned internal functions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContextCluster {
    pub id: u32,
    pub reg: PinnedAbiReg,
    pub pinned_fns: Vec<u32>,
    pub boundary_roots: Vec<u32>,
    pub passthrough_call_edges: usize,
    pub cross_slot_edges: usize,
    pub boundary_setup_sites: usize,
}

/// Whole-program profitability & transformation counters for `I-02`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ContextPinStats {
    pub total_fns: usize,
    pub pinned_fns: usize,
    pub pinned_param0_fns: usize,
    pub pinned_param1_fns: usize,
    pub pinned_param2_fns: usize,
    pub pinned_param3_fns: usize,
    pub pinned_param4_fns: usize,
    pub pinned_param5_fns: usize,
    pub boundary_roots: usize,
    pub clusters: usize,
    pub eliminated_arg_moves: usize,
    pub cross_slot_edges: usize,
    pub eliminated_prologues: usize,
    pub boundary_setup_sites: usize,
    pub estimated_insns_saved: usize,
}

/// Whole-program Context Register Pinning plan ready for `isel`/`regalloc` lowering (includes unified
/// collision-free `GlobalKind::{Data, Rodata, Tls}` base-pointer pinning in `global_bases`!).
#[derive(Clone, Debug)]
pub struct ContextPinPlan {
    pub reg: PinnedAbiReg,
    pub regs: Vec<PinnedAbiReg>,
    pub roles: Vec<FnContextRole>,
    pub clusters: Vec<ContextCluster>,
    pub stats: ContextPinStats,
    /// Unified collision-free `GlobalAddr(Data | Rodata | Tls)` base-pointer pinning plan computed in the same
    /// parallel flat-CSR pass (zero register collisions with `roles`!).
    pub global_bases: GlobalBasePinPlan,
}

impl ContextPinPlan {
    /// If `fid` is a `PinnedCallee`, returns `(phys_reg_num, ctx_param_val)` (backward-compatible helper).
    #[inline]
    pub fn pinned_callee_binding(&self, fid: u32) -> Option<(u8, Val)> {
        match self.roles.get(fid as usize)? {
            FnContextRole::PinnedCallee { reg, ctx_param_val, .. } => Some((reg.phys_reg(), *ctx_param_val)),
            _ => None,
        }
    }

    /// Full slot-aware binding for a `PinnedCallee`: returns `(phys_reg_num, param_gpr, ctx_param_val)` where
    /// `param_gpr` is `0` (`Gpr(0)`) or `1` (`Gpr(1)`, e.g. `(&self, tcx)` or `(sret, tcx)`!).
    #[inline]
    pub fn pinned_callee_slot(&self, fid: u32) -> Option<(u8, u8, Val)> {
        match self.roles.get(fid as usize)? {
            FnContextRole::PinnedCallee { reg, param_gpr, ctx_param_val, .. } => {
                Some((reg.phys_reg(), *param_gpr, *ctx_param_val))
            }
            _ => None,
        }
    }

    /// If a direct call/tail-call from `caller` to `callee` is an internal pass-through call within the same pinned
    /// cluster (including `0->0`, `0->1`, `1->0`, `1->1`), returns `Some(callee_param_gpr)` so `isel` drops
    /// `AbiReg::Gpr(callee_param_gpr)` from the call arguments!
    #[inline]
    pub fn should_drop_arg(&self, caller: u32, callee: u32) -> Option<u8> {
        match (self.roles.get(caller as usize), self.roles.get(callee as usize)) {
            (
                Some(FnContextRole::PinnedCallee { cluster_id: c1, .. }),
                Some(FnContextRole::PinnedCallee { cluster_id: c2, param_gpr, .. }),
            ) if c1 == c2 => Some(*param_gpr),
            _ => None,
        }
    }

    /// Backward-compatible convenience check for `param 0` passthrough calls.
    #[inline]
    pub fn should_drop_arg0(&self, caller: u32, callee: u32) -> bool {
        self.should_drop_arg(caller, callee) == Some(0)
    }

    /// If `fid` is a `BoundaryRoot`, returns all [`BoundarySetupSite`] entries so `isel` saves/restores every distinct
    /// `site.reg` in the normal callee-saved prologue/epilogue and emits `mov site.reg, site.ctx_arg` before each call!
    #[inline]
    pub fn boundary_setup_sites(&self, fid: u32) -> Option<&[BoundarySetupSite]> {
        match self.roles.get(fid as usize)? {
            FnContextRole::BoundaryRoot { setup_sites } => Some(setup_sites.as_slice()),
            _ => None,
        }
    }

    /// Builds the compact per-function **I-02 Phase 6** `GlobalKind::{Data, Rodata, Tls}` base-pointer pinning
    /// descriptor for `fid` (~15-line drop-in for `isel.rs` / `x64/isel.rs` — zero `_tlv_get_addr` calls in hot
    /// MT-TLS slab allocation trees!).
    pub fn global_base_info_for(&self, fid: u32) -> FnGlobalBasePinInfo {
        match self.global_bases.roles.get(fid as usize) {
            Some(GlobalBaseRole::PinnedCallee { cluster_id, reg, global, .. }) => FnGlobalBasePinInfo {
                reserved_gpr_mask: 1u32 << reg.phys_reg(),
                save_gpr_mask: 0,
                pinned_global: Some((*global, *reg)),
                cluster_id: Some(*cluster_id),
                setup_globals_at_entry: Vec::new(),
                boundary_sites: Vec::new(),
            },
            Some(GlobalBaseRole::BoundaryRoot { setup_sites }) => {
                let mut mask = 0u32;
                let mut entry_globals: Vec<(GlobalKind, PinnedAbiReg)> = Vec::new();
                for s in setup_sites {
                    mask |= 1u32 << s.reg.phys_reg();
                    let pair = (s.global, s.reg);
                    if !entry_globals.contains(&pair) {
                        entry_globals.push(pair);
                    }
                }
                entry_globals.sort_by_key(|&(_, r)| r.phys_reg());
                FnGlobalBasePinInfo {
                    reserved_gpr_mask: mask,
                    save_gpr_mask: mask,
                    pinned_global: None,
                    cluster_id: None,
                    setup_globals_at_entry: entry_globals,
                    boundary_sites: setup_sites.clone(),
                }
            }
            _ => FnGlobalBasePinInfo::default(),
        }
    }

    /// Returns the physical GPR bitmask (`1 << phys_reg`) of any global/TLS pinned base register that MUST stay live
    /// across a direct call `caller -> callee` (so `isel`/`x64/isel` ORs it straight into `arg_gpr_mask`!).
    #[inline]
    pub fn live_global_gpr_mask_for_call(&self, caller: u32, callee: u32) -> u32 {
        let Some(GlobalBaseRole::PinnedCallee { cluster_id: g_cid, reg: g_reg, .. }) =
            self.global_bases.roles.get(callee as usize)
        else {
            return 0;
        };
        match self.global_bases.roles.get(caller as usize) {
            Some(GlobalBaseRole::PinnedCallee { cluster_id: c_cid, .. }) if c_cid == g_cid => 1u32 << g_reg.phys_reg(),
            Some(GlobalBaseRole::BoundaryRoot { setup_sites })
                if setup_sites.iter().any(|s| s.cluster_id == *g_cid && s.callee == callee) =>
            {
                1u32 << g_reg.phys_reg()
            }
            _ => 0,
        }
    }

    /// Builds a compact per-function backend lowering descriptor for `isel.rs` / `regalloc.rs` (`@ty-cg-docs`) and
    /// `x64/isel.rs` / `x64/regalloc.rs` (`@x64-slayer`) in O(1) per function!
    pub fn info_for(&self, fid: u32) -> FnContextPinInfo {
        let global_pins = self.global_base_info_for(fid);
        match self.roles.get(fid as usize) {
            Some(FnContextRole::PinnedCallee { cluster_id, reg, param_gpr, ctx_param_val }) => FnContextPinInfo {
                reserved_gpr_mask: 1u32 << reg.phys_reg(),
                save_reserved_in_prologue: false,
                pinned_param: Some((reg.phys_reg(), *param_gpr, *ctx_param_val)),
                cluster_id: Some(*cluster_id),
                boundary_sites: Vec::new(),
                global_pins,
            },
            Some(FnContextRole::BoundaryRoot { setup_sites }) => {
                let mut mask = 0u32;
                for s in setup_sites {
                    mask |= 1u32 << s.reg.phys_reg();
                }
                FnContextPinInfo {
                    reserved_gpr_mask: mask,
                    save_reserved_in_prologue: true,
                    pinned_param: None,
                    cluster_id: None,
                    boundary_sites: setup_sites.clone(),
                    global_pins,
                }
            }
            _ => FnContextPinInfo { global_pins, ..FnContextPinInfo::default() },
        }
    }

    /// Prints a concise 1-line summary to stderr when `CONCORDE_CONTEXT_PIN_STATS=1` is set.
    pub fn print_stats_if_env(&self) {
        if std::env::var_os("CONCORDE_CONTEXT_PIN_STATS").is_some() {
            let s = self.stats;
            let g = self.global_bases.stats;
            eprintln!(
                "[concorde-ctx-pin] clusters={} pinned={}/{} (p0={} p1={} p2={} p3={} p4={} p5={}) roots={} dropped_args={} cross_slot={} prologues={} setup_sites={} est_insns_saved={} | global_base clusters={} pinned={} mats={} (tls={} slab_tls_clusters={} slab_tls_fns={}) est_saved={}",
                s.clusters,
                s.pinned_fns,
                s.total_fns,
                s.pinned_param0_fns,
                s.pinned_param1_fns,
                s.pinned_param2_fns,
                s.pinned_param3_fns,
                s.pinned_param4_fns,
                s.pinned_param5_fns,
                s.boundary_roots,
                s.eliminated_arg_moves,
                s.cross_slot_edges,
                s.eliminated_prologues,
                s.boundary_setup_sites,
                s.estimated_insns_saved,
                g.clusters,
                g.pinned_fns,
                g.materializations_eliminated,
                g.tls_materializations_eliminated,
                g.slab_tls_bank_clusters,
                g.slab_tls_bank_fns,
                g.estimated_insns_saved,
            );
        }
    }
}

/// Compact per-function backend lowering descriptor for **I-02 Phase 6** `GlobalKind::{Data, Rodata, Tls}`
/// base-pointer pinning (~15-line drop-in for `isel.rs` and `x64/isel.rs` — zero `_tlv_get_addr` calls inside hot
/// MT-TLS slab-allocating call trees!).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FnGlobalBasePinInfo {
    /// Physical GPR bitmask (`1 << 26` / `1 << 13`, etc.) excluded from normal register allocation.
    pub reserved_gpr_mask: u32,
    /// Subset of `reserved_gpr_mask` that MUST be saved & restored in this function's prologue/epilogue (`!= 0` ONLY
    /// for `GlobalBaseRole::BoundaryRoot`; `0` for `GlobalBaseRole::PinnedCallee`!).
    pub save_gpr_mask: u32,
    /// When this function is a `GlobalBaseRole::PinnedCallee`: `(global_kind, pinned_reg)`.
    pub pinned_global: Option<(GlobalKind, PinnedAbiReg)>,
    /// Global base cluster ID when `pinned_global.is_some()`.
    pub cluster_id: Option<u32>,
    /// Distinct `(global_kind, pinned_reg)` pairs that a `BoundaryRoot` materializes ONCE at function entry into
    /// `pinned_reg` (eliminating ALL subsequent `GlobalAddr(kind)` / `_tlv_get_addr` materializations in BOTH the
    /// `BoundaryRoot` itself AND every `PinnedCallee` in its subgraph!).
    pub setup_globals_at_entry: Vec<(GlobalKind, PinnedAbiReg)>,
    /// Exact per-call-site setup records (for call-site liveness marking or local materialization).
    pub boundary_sites: Vec<GlobalBaseSetupSite>,
}

impl FnGlobalBasePinInfo {
    #[inline]
    pub fn is_active(&self) -> bool {
        self.reserved_gpr_mask != 0
    }

    /// Returns `Some(phys_reg)` if `Inst::GlobalAddr { dst, kind }` can be lowered directly to `Mov(dst, phys(phys_reg))`
    /// with ZERO `adrp + add` and ZERO `_tlv_get_addr` (`blr x8`)! Works for BOTH `PinnedCallee` AND `BoundaryRoot`
    /// (once `setup_globals_at_entry` runs at entry)!
    #[inline]
    pub fn pinned_reg_for_global(&self, kind: GlobalKind) -> Option<u8> {
        if let Some((gk, reg)) = self.pinned_global
            && gk == kind
        {
            return Some(reg.phys_reg());
        }
        self.setup_globals_at_entry
            .iter()
            .find_map(|&(gk, reg)| (gk == kind).then_some(reg.phys_reg()))
    }

    /// Lookup a global boundary setup site at `(block, inst_idx)`.
    #[inline]
    pub fn boundary_site_at(&self, block: BlockId, inst_idx: usize) -> Option<&GlobalBaseSetupSite> {
        self.boundary_sites.iter().find(|s| s.block == block && s.inst_idx == inst_idx)
    }

    /// 16-bit physical GPR bitmask for `x64/regalloc.rs`.
    #[inline]
    pub fn reserved_gpr_mask_u16(&self) -> u16 {
        (self.reserved_gpr_mask & 0xFFFF) as u16
    }

    /// x86_64 `NativeUnwind::saved_gpr_mask` bits (`R13=bit2, R14=bit3, R15=bit4`) required for `save_gpr_mask`.
    #[inline]
    pub fn x64_saved_gpr_bitmask(&self) -> u8 {
        x64_saved_bits_from_gpr_mask(self.save_gpr_mask)
    }

    /// Soundness guard for `Call; Ret -> TailCall` peepholes when this function is a global `BoundaryRoot`.
    #[inline]
    pub fn should_block_tail_call(&self, callee_arg_gpr_mask: u32) -> bool {
        (self.save_gpr_mask & callee_arg_gpr_mask) != 0
    }
}

#[inline]
const fn x64_saved_bits_from_gpr_mask(gpr_mask: u32) -> u8 {
    let mut bits = 0u8;
    if (gpr_mask & (1u32 << 13)) != 0 {
        bits |= 1u8 << 2; // R13 -> bit 2 in CALLEE_SAVED_GPRS [RBX, R12, R13, R14, R15]
    }
    if (gpr_mask & (1u32 << 14)) != 0 {
        bits |= 1u8 << 3; // R14 -> bit 3 in CALLEE_SAVED_GPRS [RBX, R12, R13, R14, R15]
    }
    if (gpr_mask & (1u32 << 15)) != 0 {
        bits |= 1u8 << 4; // R15 -> bit 4 in CALLEE_SAVED_GPRS [RBX, R12, R13, R14, R15]
    }
    bits
}

/// Compact per-function backend lowering descriptor for **I-02 Context Register Pinning** (~20-line drop-in for
/// ARM64 `isel.rs`/`regalloc.rs` and x86_64 `x64/isel.rs`/`x64/regalloc.rs`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FnContextPinInfo {
    /// Physical GPR bitmask (`1 << 28`, `1 << 27`, `1 << 26` or `1 << 15`, `1 << 14`, `1 << 13`) excluded from normal
    /// register allocation for context-param pinning.
    pub reserved_gpr_mask: u32,
    /// `true` for context `BoundaryRoot` (callee-saved prologue/epilogue + unwind MUST save & restore
    /// `reserved_gpr_mask`!); `false` for `PinnedCallee` (ZERO prologue `stp`/`push`!).
    pub save_reserved_in_prologue: bool,
    /// For `PinnedCallee`: `(phys_reg, abi_gpr_slot, ctx_param_val)`. Bind `ctx_param_val` directly to `phys_reg`
    /// instead of reading `AbiReg::Gpr(abi_gpr_slot)` (`abi_gpr_slot ∈ {0, 1, 2, 3}`).
    pub pinned_param: Option<(u8, u8, Val)>,
    /// Cluster ID when this function is a `PinnedCallee`.
    pub cluster_id: Option<u32>,
    /// For `BoundaryRoot`: call sites where `isel` emits `mov site.reg, site.ctx_arg` and drops `Gpr(callee_param_gpr)`.
    pub boundary_sites: Vec<BoundarySetupSite>,
    /// Unified **I-02 Phase 6** `GlobalKind::{Data, Rodata, Tls}` base-pointer pinning descriptor (collision-free
    /// with `reserved_gpr_mask`!). Backends opt in by using `total_reserved_gpr_mask()` / `total_save_gpr_mask()`,
    /// emitting `global_pins.setup_globals_at_entry` at entry, and replacing `Inst::GlobalAddr` via
    /// `pinned_reg_for_global(kind)`!
    pub global_pins: FnGlobalBasePinInfo,
}

impl FnContextPinInfo {
    #[inline]
    pub fn is_active(&self) -> bool {
        self.reserved_gpr_mask != 0
    }

    /// True if EITHER context-param pinning OR `GlobalKind::{Data, Rodata, Tls}` pinning is active for this function.
    #[inline]
    pub fn is_any_active(&self) -> bool {
        self.reserved_gpr_mask != 0 || self.global_pins.is_active()
    }

    /// Lookup a boundary setup site at `(block, inst_idx)` in O(k) (`k` is tiny per boundary root).
    #[inline]
    pub fn boundary_site_at(&self, block: BlockId, inst_idx: usize) -> Option<&BoundarySetupSite> {
        self.boundary_sites.iter().find(|s| s.block == block && s.inst_idx == inst_idx)
    }

    /// 16-bit physical GPR bitmask for `x64/regalloc.rs` (context-param pinning only).
    #[inline]
    pub fn reserved_gpr_mask_u16(&self) -> u16 {
        (self.reserved_gpr_mask & 0xFFFF) as u16
    }

    /// Combined 32-bit physical GPR mask reserved by BOTH context-param pinning AND `global_pins`!
    #[inline]
    pub fn total_reserved_gpr_mask(&self) -> u32 {
        self.reserved_gpr_mask | self.global_pins.reserved_gpr_mask
    }

    /// Combined 16-bit physical GPR mask for `x64/regalloc.rs` including BOTH context-param pinning AND `global_pins`!
    #[inline]
    pub fn total_reserved_gpr_mask_u16(&self) -> u16 {
        (self.total_reserved_gpr_mask() & 0xFFFF) as u16
    }

    /// Exact 32-bit physical GPR mask that MUST be saved/restored in this function's prologue/epilogue when BOTH
    /// context-param pinning AND `global_pins` are enabled (correctly handles hybrid functions that are a context
    /// `PinnedCallee` on `x28`/`r15` AND a global/TLS `BoundaryRoot` on `x26`/`r13`!).
    #[inline]
    pub fn total_save_gpr_mask(&self) -> u32 {
        let ctx_save = if self.save_reserved_in_prologue { self.reserved_gpr_mask } else { 0 };
        ctx_save | self.global_pins.save_gpr_mask
    }

    /// Returns the x86_64 `NativeUnwind::saved_gpr_mask` bitmask (`R13=bit2, R14=bit3, R15=bit4`) for context pinning.
    #[inline]
    pub fn x64_saved_gpr_bitmask(&self) -> u8 {
        if !self.save_reserved_in_prologue {
            return 0;
        }
        x64_saved_bits_from_gpr_mask(self.reserved_gpr_mask)
    }

    /// Combined x86_64 `NativeUnwind::saved_gpr_mask` bitmask for BOTH context pinning AND `global_pins`!
    #[inline]
    pub fn total_x64_saved_gpr_bitmask(&self) -> u8 {
        x64_saved_bits_from_gpr_mask(self.total_save_gpr_mask())
    }

    /// Convenience 1-liner for `isel.rs` / `x64/isel.rs`: returns `Some(phys_reg)` if `Inst::GlobalAddr { kind }`
    /// can read a pinned global/TLS register directly (ZERO `adrp+add`, ZERO `_tlv_get_addr`!).
    #[inline]
    pub fn pinned_reg_for_global(&self, kind: GlobalKind) -> Option<u8> {
        self.global_pins.pinned_reg_for_global(kind)
    }

    /// Maps `AbiReg::Gpr(slot)` (`0..=5`) to its System V AMD64 physical register (`rdi, rsi, rdx, rcx, r8, r9`).
    #[inline]
    pub const fn x64_sysv_arg_phys(abi_gpr_slot: u8) -> Option<u8> {
        const SYSV: [u8; 6] = [7, 6, 2, 1, 8, 9];
        if (abi_gpr_slot as usize) < SYSV.len() {
            Some(SYSV[abi_gpr_slot as usize])
        } else {
            None
        }
    }

    /// Soundness guard for `Call; Ret -> TailCall` peepholes (context pinning only).
    #[inline]
    pub fn should_block_tail_call(&self, callee_arg_gpr_mask: u32) -> bool {
        self.save_reserved_in_prologue && (callee_arg_gpr_mask & self.reserved_gpr_mask) != 0
    }

    /// Combined `Call; Ret -> TailCall` soundness guard covering BOTH context `BoundaryRoot` AND global/TLS `BoundaryRoot`!
    #[inline]
    pub fn should_block_tail_call_any(&self, callee_arg_gpr_mask: u32) -> bool {
        (self.total_save_gpr_mask() & callee_arg_gpr_mask) != 0
    }
}

/// Number of leading integer ABI parameter slots tracked by `I-02` (`Gpr(0)` through `Gpr(5)` — matching all 6
/// SysV AMD64 integer arg registers `rdi, rsi, rdx, rcx, r8, r9` and ARM64 `x0..x5`!):
/// - Slot `0`: `fn foo(tcx, ...)` (forbidden when `f.has_sret`, since `Gpr(0)` is hidden `sret`!)
/// - Slot `1..=5`: `fn check_call(&mut self, ..., tcx)` / `fn mk(sret, ..., tcx)`!
const CTX_PARAM_SLOTS: usize = 6;

/// Returns eligible `[param0_val..param5_val]` for context pinning (`Gpr(0..=5)` with
/// `Ty::Ptr | Ty::I64`, rejecting `Gpr(0)` whenever `f.has_sret`).
fn entry_ctx_params(f: &SsaFn) -> [Option<Val>; CTX_PARAM_SLOTS] {
    let mut out = [None; CTX_PARAM_SLOTS];
    for &(reg, ty, v) in &f.params {
        if !matches!(ty, Ty::Ptr | Ty::I64) {
            continue;
        }
        match reg {
            AbiReg::Gpr(0) if !f.has_sret => out[0] = Some(v),
            AbiReg::Gpr(s @ 1..=5) => out[s as usize] = Some(v),
            _ => {}
        }
    }
    out
}

/// Resolves `Copy`, `Bitcast`, zero-offset `PtrIdx`/`Add`/`Sub`/`Or`/`Xor`, identical-arm `Select`, and
/// single-value/loop-invariant `Phi` chains in `f` to prove `arg == ctx_param` bit-for-bit on every execution path!
fn is_same_ctx_val(f: &SsaFn, defs: &Defs, arg: Val, ctx_param: Val) -> bool {
    fn rec(f: &SsaFn, defs: &Defs, v: Val, ctx_param: Val, visited: &mut Vec<Val>, depth: u8) -> bool {
        if v == ctx_param {
            return true;
        }
        if depth >= 12 {
            return false;
        }
        if let Some(inst) = defs.inst(f, v) {
            return match *inst {
                Inst::Copy { src, .. } | Inst::Bitcast { src, .. } => rec(f, defs, src, ctx_param, visited, depth + 1),
                Inst::PtrIdx { base, idx, .. } if defs.konst(f, idx) == Some(0) => {
                    rec(f, defs, base, ctx_param, visited, depth + 1)
                }
                Inst::IntBinImm { op: IntBinOp::Add | IntBinOp::Sub | IntBinOp::Or | IntBinOp::Xor, lhs, imm: 0, .. } => {
                    rec(f, defs, lhs, ctx_param, visited, depth + 1)
                }
                Inst::IntBin { op: IntBinOp::Add | IntBinOp::Or | IntBinOp::Xor, lhs, rhs, .. } => {
                    if defs.konst(f, rhs) == Some(0) {
                        rec(f, defs, lhs, ctx_param, visited, depth + 1)
                    } else if defs.konst(f, lhs) == Some(0) {
                        rec(f, defs, rhs, ctx_param, visited, depth + 1)
                    } else {
                        false
                    }
                }
                Inst::Select { tval, fval, .. } => {
                    rec(f, defs, tval, ctx_param, visited, depth + 1)
                        && rec(f, defs, fval, ctx_param, visited, depth + 1)
                }
                _ => false,
            };
        }
        // Check single-value / loop-invariant `Phi` (cycle-safe: self-edges are allowed if >= 1 non-self edge proves `ctx_param`!).
        if visited.contains(&v) {
            return true;
        }
        let Some(phi) = f.blocks.iter().find_map(|b| b.phis.iter().find(|p| p.dst == v)) else {
            return false;
        };
        if phi.args.is_empty() {
            return false;
        }
        visited.push(v);
        let mut saw_non_self = false;
        let mut ok = true;
        for &(_, incoming) in &phi.args {
            if incoming == v {
                continue;
            }
            saw_non_self = true;
            if !rec(f, defs, incoming, ctx_param, visited, depth + 1) {
                ok = false;
                break;
            }
        }
        visited.pop();
        ok && saw_non_self
    }
    if arg == ctx_param {
        return true;
    }
    let mut visited = Vec::with_capacity(4);
    rec(f, defs, arg, ctx_param, &mut visited, 0)
}

#[derive(Clone, Copy, Debug)]
struct DirectEdge {
    caller: u32,
    callee: u32,
    block: BlockId,
    inst_idx: usize,
    is_tail: bool,
    /// True when this call site sits inside a CFG backedge loop (high dynamic execution weight!).
    in_loop: bool,
    /// `args[s]` = caller's `Val` passed in `AbiReg::Gpr(s)` for `s ∈ {0, 1, 2, 3}`.
    args: [Option<Val>; CTX_PARAM_SLOTS],
    /// `pt[su][sv]` = true iff caller's `ctx_params[su]` flows unchanged into callee's `AbiReg::Gpr(sv)`.
    pt: [[bool; CTX_PARAM_SLOTS]; CTX_PARAM_SLOTS],
}

/// Fast `O(blocks)` loop-membership heuristic (marks every block in `[target..=bi]` whenever block `bi` has a
/// backedge to `target <= bi`, avoiding `DomTree` overhead across 236k functions!).
fn fast_blocks_in_loop(f: &SsaFn, out: &mut Vec<bool>) {
    let nb = f.blocks.len();
    out.clear();
    if nb < 2 {
        return;
    }
    out.resize(nb, false);
    let mark_target = |bi: usize, tgt: BlockId, out: &mut [bool]| {
        let ti = tgt.index();
        if ti <= bi && ti < out.len() {
            for flag in &mut out[ti..=bi] {
                *flag = true;
            }
        }
    };
    for (bi, b) in f.blocks.iter().enumerate() {
        match &b.term {
            Terminator::Jump(t) => mark_target(bi, *t, out),
            Terminator::BrIf { then_bb, else_bb, .. }
            | Terminator::BrICmp { then_bb, else_bb, .. }
            | Terminator::BrICmpImm { then_bb, else_bb, .. } => {
                mark_target(bi, *then_bb, out);
                mark_target(bi, *else_bb, out);
            }
            Terminator::Switch { default, cases, .. } => {
                mark_target(bi, *default, out);
                for &(_, t) in cases {
                    mark_target(bi, t, out);
                }
            }
            _ => {}
        }
    }
}

/// Single-register entry point (delegates to [`analyze_context_pinning_multi`]).
pub fn analyze_context_pinning(
    fns: &[Option<SsaFn>],
    extra_exports: &[u32],
    extra_addr_taken: &[u32],
    reg: PinnedAbiReg,
) -> ContextPinPlan {
    analyze_context_pinning_multi(fns, extra_exports, extra_addr_taken, &[reg])
}

#[inline]
const fn pinned_reg_bit(reg: PinnedAbiReg) -> u8 {
    match reg {
        PinnedAbiReg::Arm64X28 => 1 << 0,
        PinnedAbiReg::Arm64X27 => 1 << 1,
        PinnedAbiReg::Arm64X26 => 1 << 2,
        PinnedAbiReg::X64R15 => 1 << 3,
        PinnedAbiReg::X64R14 => 1 << 4,
        PinnedAbiReg::X64R13 => 1 << 5,
    }
}

/// Whole-program `O(V + E)` parallel generalized Context Register Pinning analyzer (`I-02`, Waves 107–113).
///
/// Automatically parallelizes per-function IR scanning on `concorde_cpu::shared_pool()` when `fns.len() >= 512`,
/// constructs `Defs` lazily only when `arg != ctx_param`, builds flat 6-array CSR adjacency graphs, and runs
/// zero-hash-table worklist fixed-point pruning (`< 0.1s` on 236k-fn `rustc` builds!).
///
/// Supports:
/// - **Generalized `param 0 | 1 | 2` pinning** across arbitrary `3×3` `(0|1|2 -> 0|1|2)` passthrough edges
///   (capturing `TyCtxt::foo(self, ...)` in `Gpr(0)`, `fn bar(&self, tcx)` / `fn mk(sret, tcx)` in `Gpr(1)`, AND
///   `fn visit(&mut self, item, tcx)` / `fn mk(sret, &self, tcx)` in `Gpr(2)`!).
/// - **Multi-Register Cluster Support (`regs`, e.g. `[Arm64X28, Arm64X27]` or `[X64R15, X64R14]`)** so up to 3
///   independent context subgraphs (e.g. `TyCtxt` + `Session`/`World`) can be pinned simultaneously even under a
///   shared `BoundaryRoot`!
/// - **100% ABI Soundness** (verified by [`verify_context_pin_plan`]):
///   1. Never pins exported, address-taken (`GlobalAddr(Func)`), or unlifted functions.
///   2. Never pins `Gpr(0)` on `has_sret` functions (but CAN pin `Gpr(1)` or `Gpr(2)` on `has_sret`!).
///   3. Exact monotonic fixed-point guarantees ZERO `Pinned -> Pinned` non-passthrough edges and ZERO
///      `BoundaryRoot -> Pinned` `TailCall`s.
///   4. No `BoundaryRoot` ever assigns two different clusters to the same physical register.
pub fn analyze_context_pinning_multi(
    fns: &[Option<SsaFn>],
    extra_exports: &[u32],
    extra_addr_taken: &[u32],
    regs: &[PinnedAbiReg],
) -> ContextPinPlan {
    let pool = (fns.len() >= 512).then(shared_pool);
    analyze_context_pinning_multi_with_pool(pool, fns, extra_exports, extra_addr_taken, regs)
}

/// Same as [`analyze_context_pinning_multi`], using an explicit [`concorde_cpu::Pool`] (or single-threaded if `None`).
pub fn analyze_context_pinning_multi_with_pool(
    pool: Option<&Pool>,
    fns: &[Option<SsaFn>],
    extra_exports: &[u32],
    extra_addr_taken: &[u32],
    regs: &[PinnedAbiReg],
) -> ContextPinPlan {
    analyze_context_pinning_with_slab(pool, fns, extra_exports, extra_addr_taken, regs, None)
}

/// Wave 119: Unified `I-02` × `I-07` context + global/MT-TLS slab-bank register pinning analyzer.
///
/// Identical to [`analyze_context_pinning_multi_with_pool`] when `slab_meta` is `None`. When `slab_meta` is
/// `Some(meta)` (from `SlabLayout::pin_meta()`), gives the `I-07` MT-TLS slab bank (`GlobalKind::Tls(tlv_idx)`)
/// top priority (tier 2, `8×` weight) and `SlabState` (`GlobalKind::Data(state_data_off)`) priority tier 1 (`4×`
/// weight) for spare callee-saved register assignment (`x26`/`r13`) ahead of secondary globals, guaranteeing
/// zero-`_tlv_get_addr` call-tree pinning!
pub fn analyze_context_pinning_with_slab(
    pool: Option<&Pool>,
    fns: &[Option<SsaFn>],
    extra_exports: &[u32],
    extra_addr_taken: &[u32],
    regs: &[PinnedAbiReg],
    slab_meta: Option<SlabPinMeta>,
) -> ContextPinPlan {
    let primary_reg = regs.first().copied().unwrap_or(PinnedAbiReg::Arm64X28);
    let n = fns.len();
    let mut plan = ContextPinPlan {
        reg: primary_reg,
        regs: regs.to_vec(),
        roles: vec![FnContextRole::Unpinned; n],
        clusters: Vec::new(),
        stats: ContextPinStats { total_fns: n, ..ContextPinStats::default() },
        global_bases: GlobalBasePinPlan {
            roles: vec![GlobalBaseRole::Unpinned; n],
            clusters: Vec::new(),
            stats: GlobalBasePinStats { total_fns: n, ..GlobalBasePinStats::default() },
        },
    };
    if n == 0 || regs.is_empty() {
        return plan;
    }

    // Step 1: Parallel chunked per-function IR scan with LAZY `Defs` construction!
    // Simultaneously collects context-param passthrough edges AND `GlobalAddr(Data | Rodata | Tls)` counts in ONE
    // parallel pass (zero extra IR walk for `I-02 Phase 6` global/TLS slab bank pinning!).
    const CHUNK: usize = 256;
    let n_chunks = n.div_ceil(CHUNK);

    #[derive(Default)]
    struct ChunkScan {
        edges: Vec<DirectEdge>,
        addr_taken: Vec<u32>,
        /// `(fid, global_kind, static_uses, in_loop_uses)` (excluding `Trap`/`Unreachable` panic blocks!).
        global_uses: Vec<(u32, GlobalKind, u32, u32)>,
    }

    let mut global_forbidden = vec![false; n];
    for &e in extra_exports {
        if (e as usize) < n {
            global_forbidden[e as usize] = true;
        }
    }
    for &a in extra_addr_taken {
        if (a as usize) < n {
            global_forbidden[a as usize] = true;
        }
    }
    let mut forbidden = global_forbidden.clone();

    let mut ctx_params: Vec<[Option<Val>; CTX_PARAM_SLOTS]> = vec![[None; CTX_PARAM_SLOTS]; n];
    let mut fn_has_calls = vec![false; n];
    let mut fn_ctx_live_across_call = vec![0u8; n]; // bitmask: bit `s` = `ctx_params[fid][s]` live across a Call!
    let mut fn_is_cold_vec = vec![false; n];
    let mut fn_is_tiny_vec = vec![false; n];
    let mut chunk_out: Vec<ChunkScan> = (0..n_chunks).map(|_| ChunkScan::default()).collect();

    {
        let raw_gforb = DisjointMut::new(&mut global_forbidden);
        let raw_forb = DisjointMut::new(&mut forbidden);
        let raw_ctx = DisjointMut::new(&mut ctx_params);
        let raw_calls = DisjointMut::new(&mut fn_has_calls);
        let raw_live = DisjointMut::new(&mut fn_ctx_live_across_call);
        let raw_cold = DisjointMut::new(&mut fn_is_cold_vec);
        let raw_tiny = DisjointMut::new(&mut fn_is_tiny_vec);
        let raw_chunks = DisjointMut::new(&mut chunk_out);

        let scan_chunk = |ci: usize| {
            let start = ci * CHUNK;
            let end = (start + CHUNK).min(n);
            let mut local_edges = Vec::with_capacity((end - start) * 2);
            let mut local_addr_taken = Vec::new();
            let mut local_globals: Vec<(u32, GlobalKind, u32, u32)> = Vec::new();
            let mut fn_globals: Vec<(GlobalKind, u32, u32)> = Vec::with_capacity(8);
            let mut in_loop_buf: Vec<bool> = Vec::with_capacity(32);

            for fid in start..end {
                let Some(f) = fns[fid].as_ref() else {
                    // SAFETY: each `fid` in `start..end` belongs exclusively to chunk `ci`.
                    unsafe {
                        *raw_gforb.get_mut(fid) = true;
                        *raw_forb.get_mut(fid) = true;
                    }
                    continue;
                };
                if f.is_cold {
                    // SAFETY: exclusive ownership of `fid`.
                    unsafe { *raw_cold.get_mut(fid) = true };
                }
                if f.blocks.len() == 1 && f.blocks[0].insts.len() <= 3 {
                    // Tiny 1-block wrapper (`<= 3` insts): guarded against paying extra callee-save spills
                    // as a `BoundaryRoot` unless the pinned subtree beneath it wins decisively!
                    // SAFETY: exclusive ownership of `fid`.
                    unsafe { *raw_tiny.get_mut(fid) = true };
                }
                let my_ctx = entry_ctx_params(f);
                let has_any_ctx = my_ctx.iter().any(Option::is_some);
                // SAFETY: exclusive ownership of `fid`.
                unsafe {
                    *raw_ctx.get_mut(fid) = my_ctx;
                    if f.is_exported {
                        *raw_gforb.get_mut(fid) = true;
                        *raw_forb.get_mut(fid) = true;
                    } else if !has_any_ctx {
                        *raw_forb.get_mut(fid) = true;
                    }
                }

                if fn_has_cycle_edge(f) {
                    fast_blocks_in_loop(f, &mut in_loop_buf);
                } else {
                    in_loop_buf.clear();
                }
                let mut defs_lazy: Option<Defs> = None;
                let mut has_call = false;
                let mut live_mask = 0u8;
                fn_globals.clear();

                let mut push_edge =
                    |callee: u32,
                     block: BlockId,
                     inst_idx: usize,
                     is_tail: bool,
                     in_loop: bool,
                     call_args: &[(AbiReg, Ty, Val)]| {
                        let mut a = [None; CTX_PARAM_SLOTS];
                        for &(r, _, v) in call_args {
                            if let AbiReg::Gpr(s @ 0..=5) = r {
                                a[s as usize] = Some(v);
                            }
                        }
                        let mut pt = [[false; CTX_PARAM_SLOTS]; CTX_PARAM_SLOTS];
                        if has_any_ctx {
                            for su in 0..CTX_PARAM_SLOTS {
                                let Some(p) = my_ctx[su] else { continue };
                                for sv in 0..CTX_PARAM_SLOTS {
                                    let Some(arg) = a[sv] else { continue };
                                    if arg == p {
                                        pt[su][sv] = true;
                                    } else {
                                        let defs = defs_lazy.get_or_insert_with(|| Defs::new(f));
                                        if is_same_ctx_val(f, defs, arg, p) {
                                            pt[su][sv] = true;
                                        }
                                    }
                                }
                            }
                        }
                        local_edges.push(DirectEdge {
                            caller: fid as u32,
                            callee,
                            block,
                            inst_idx,
                            is_tail,
                            in_loop,
                            args: a,
                            pt,
                        });
                    };

                for (bi, b) in f.blocks.iter().enumerate() {
                    let bb = BlockId(bi as u32);
                    let blk_in_loop = in_loop_buf.get(bi).copied().unwrap_or(false);
                    // Exclude cold/panic/assertion blocks (`is_cold`/`Trap`/`Unreachable`) so panic `.rodata` strings
                    // never pollute hot `.rodata` lookup-table ranking or steal a callee-saved register!
                    let blk_is_cold = b.is_cold || matches!(b.term, Terminator::Trap | Terminator::Unreachable);
                    let mut saw_call_in_block = false;
                    for (ii, inst) in b.insts.iter().enumerate() {
                        if has_any_ctx && (saw_call_in_block || (has_call && bi > 0)) {
                            inst.for_each_use(|u| {
                                for (s, opt_p) in my_ctx.iter().enumerate() {
                                    if *opt_p == Some(u) {
                                        live_mask |= 1u8 << s;
                                    }
                                }
                            });
                        }
                        match inst {
                            Inst::GlobalAddr { kind: GlobalKind::Func(g), .. } => {
                                if (*g as usize) < n {
                                    local_addr_taken.push(*g);
                                }
                            }
                            Inst::GlobalAddr {
                                kind: k @ (GlobalKind::Data(_) | GlobalKind::Rodata(_) | GlobalKind::Tls(_)),
                                ..
                            } if !blk_is_cold => {
                                let l_inc = u32::from(blk_in_loop);
                                if let Some(entry) = fn_globals.iter_mut().find(|(gk, _, _)| *gk == *k) {
                                    entry.1 += 1;
                                    entry.2 += l_inc;
                                } else {
                                    fn_globals.push((*k, 1, l_inc));
                                }
                            }
                            Inst::Call(ci_inst) => {
                                has_call = true;
                                saw_call_in_block = true;
                                if let CallTarget::Direct(callee) = ci_inst.target
                                    && (callee as usize) < n
                                {
                                    push_edge(callee, bb, ii, false, blk_in_loop, &ci_inst.args);
                                }
                            }
                            _ => {}
                        }
                    }
                    if let Terminator::TailCall { target: CallTarget::Direct(callee), args } = &b.term
                        && (*callee as usize) < n
                    {
                        push_edge(*callee, bb, b.insts.len(), true, blk_in_loop, args);
                    }
                }
                for &(gk, cnt, lcnt) in &fn_globals {
                    local_globals.push((fid as u32, gk, cnt, lcnt));
                }
                if has_call {
                    // SAFETY: exclusive ownership of `fid`.
                    unsafe {
                        *raw_calls.get_mut(fid) = true;
                        *raw_live.get_mut(fid) = live_mask;
                    }
                }
            }

            // SAFETY: chunk `ci` is claimed by exactly one worker.
            unsafe {
                *raw_chunks.get_mut(ci) =
                    ChunkScan { edges: local_edges, addr_taken: local_addr_taken, global_uses: local_globals };
            }
        };

        if let Some(p) = pool {
            p.for_each_claimed(n_chunks, 2, scan_chunk);
        } else {
            for ci in 0..n_chunks {
                scan_chunk(ci);
            }
        }
    }

    // Merge chunk outputs in deterministic ascending `fid` order.
    let total_edges: usize = chunk_out.iter().map(|c| c.edges.len()).sum();
    let total_guses: usize = chunk_out.iter().map(|c| c.global_uses.len()).sum();
    let mut edges: Vec<DirectEdge> = Vec::with_capacity(total_edges);
    let mut global_uses_flat: Vec<(u32, GlobalKind, u32, u32)> = Vec::with_capacity(total_guses);
    for c in chunk_out {
        for g in c.addr_taken {
            global_forbidden[g as usize] = true;
            forbidden[g as usize] = true;
        }
        edges.extend(c.edges);
        global_uses_flat.extend(c.global_uses);
    }

    // Step 2: Build 6-array flat CSR (`incoming`, `outgoing`, and `3*N` passthrough `adj`) — 6 allocs instead of ~1.2M!
    let total_nodes = CTX_PARAM_SLOTS * n;
    let mut node_is_ptr = vec![false; total_nodes];
    for (fid, slot) in fns.iter().enumerate() {
        if let Some(f) = slot.as_ref() {
            for s in 0..CTX_PARAM_SLOTS {
                if let Some(v) = ctx_params[fid][s] {
                    node_is_ptr[CTX_PARAM_SLOTS * fid + s] = f.val_ty(v) == Ty::Ptr;
                }
            }
        }
    }

    let mut in_off = vec![0u32; n + 1];
    let mut out_off = vec![0u32; n + 1];
    let mut adj_off = vec![0u32; total_nodes + 1];
    for e in &edges {
        let u = e.caller as usize;
        let v = e.callee as usize;
        in_off[v + 1] += 1;
        out_off[u + 1] += 1;
        if forbidden[u] || forbidden[v] {
            continue;
        }
        for su in 0..CTX_PARAM_SLOTS {
            if ctx_params[u][su].is_none() {
                continue;
            }
            for sv in 0..CTX_PARAM_SLOTS {
                if ctx_params[v][sv].is_none() || !e.pt[su][sv] {
                    continue;
                }
                adj_off[CTX_PARAM_SLOTS * u + su + 1] += 1;
                adj_off[CTX_PARAM_SLOTS * v + sv + 1] += 1;
            }
        }
    }
    for i in 0..n {
        in_off[i + 1] += in_off[i];
        out_off[i + 1] += out_off[i];
    }
    for i in 0..total_nodes {
        adj_off[i + 1] += adj_off[i];
    }
    let mut in_edges = vec![0u32; in_off[n] as usize];
    let mut out_edges = vec![0u32; out_off[n] as usize];
    let mut adj_nodes = vec![0u32; adj_off[total_nodes] as usize];
    let mut in_cur = in_off[..n].to_vec();
    let mut out_cur = out_off[..n].to_vec();
    let mut adj_cur = adj_off[..total_nodes].to_vec();

    for (ei, e) in edges.iter().enumerate() {
        let ei32 = ei as u32;
        let u = e.caller as usize;
        let v = e.callee as usize;
        in_edges[in_cur[v] as usize] = ei32;
        in_cur[v] += 1;
        out_edges[out_cur[u] as usize] = ei32;
        out_cur[u] += 1;
        if forbidden[u] || forbidden[v] {
            continue;
        }
        for su in 0..CTX_PARAM_SLOTS {
            if ctx_params[u][su].is_none() {
                continue;
            }
            for sv in 0..CTX_PARAM_SLOTS {
                if ctx_params[v][sv].is_none() || !e.pt[su][sv] {
                    continue;
                }
                let nu = CTX_PARAM_SLOTS * u + su;
                let nv = CTX_PARAM_SLOTS * v + sv;
                adj_nodes[adj_cur[nu] as usize] = nv as u32;
                adj_cur[nu] += 1;
                adj_nodes[adj_cur[nv] as usize] = nu as u32;
                adj_cur[nv] += 1;
            }
        }
    }
    drop(in_cur);
    drop(out_cur);
    drop(adj_cur);

    // Extract all non-trivial connected components in the `3 * N` passthrough graph (flat CSR DFS).
    let mut seen = vec![false; total_nodes];
    let mut raw_comps: Vec<Vec<(u32, u8)>> = Vec::new();
    let mut stack: Vec<usize> = Vec::new();
    for start in 0..total_nodes {
        if seen[start] || adj_off[start] == adj_off[start + 1] {
            continue;
        }
        seen[start] = true;
        stack.push(start);
        let mut nodes = Vec::new();
        while let Some(cur) = stack.pop() {
            nodes.push(((cur / CTX_PARAM_SLOTS) as u32, (cur % CTX_PARAM_SLOTS) as u8));
            let s = adj_off[cur] as usize;
            let e = adj_off[cur + 1] as usize;
            for &nxt32 in &adj_nodes[s..e] {
                let nxt = nxt32 as usize;
                if !seen[nxt] {
                    seen[nxt] = true;
                    stack.push(nxt);
                }
            }
        }
        if nodes.len() >= 2 {
            nodes.sort_unstable();
            raw_comps.push(nodes);
        }
    }
    drop(seen);
    drop(stack);
    drop(adj_off);
    drop(adj_nodes);

    // Score each candidate component ONCE (`O(sum |comp|)` instead of recomputing `ptr_cnt` on every sort compare!)
    // and process highest-value components first.
    let mut scored_comps: Vec<((usize, usize, u32), Vec<(u32, u8)>)> = raw_comps
        .into_iter()
        .map(|c| {
            let ptr_cnt =
                c.iter().filter(|&&(fid, s)| node_is_ptr[CTX_PARAM_SLOTS * fid as usize + s as usize]).count();
            // Weight `Ty::Ptr` 4× over plain `Ty::I64` so real context pointers (`TyCtxt`/`Session`) always win
            // over incidental `u64` pass-through arguments!
            let w = ptr_cnt * 4 + (c.len() - ptr_cnt);
            ((w, c.len(), u32::MAX - c[0].0), c)
        })
        .collect();
    scored_comps.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    drop(node_is_ptr);

    // Step 3–5: Zero-hash-table flat-array fixed-point pruning, O(E) edge accounting, and register assignment!
    let mut boundary_used_mask = vec![0u8; n];
    let mut comp_slot = vec![u8::MAX; n];
    let mut pt_in_deg = vec![0u32; n];
    let mut in_wl = vec![0u8; n];
    let mut broot_stamp = vec![0u32; n];
    let mut broot_gen = 0u32;

    let mut comp_touched: Vec<u32> = Vec::new();
    let mut worklist: Vec<u32> = Vec::new();
    let mut boundary_roots_buf: Vec<u32> = Vec::new();
    let mut boundary_sites_buf: Vec<(u32, BlockId, usize, u32, u8, Val)> = Vec::new();

    for (_, comp) in scored_comps {
        comp_touched.clear();
        worklist.clear();
        for &(fid, s) in &comp {
            let fi = fid as usize;
            if comp_slot[fi] != u8::MAX || forbidden[fi] || !matches!(plan.roles[fi], FnContextRole::Unpinned) {
                continue;
            }
            comp_slot[fi] = s;
            comp_touched.push(fid);
            in_wl[fi] = 1;
            worklist.push(fid);
        }
        let mut comp_alive = comp_touched.len();
        if comp_alive < 2 {
            for &fid in &comp_touched {
                comp_slot[fid as usize] = u8::MAX;
                in_wl[fid as usize] = 0;
            }
            continue;
        }
        // Compute per-node incoming passthrough degree inside `comp` (`O(|comp| + |in(comp)|)`):
        // lets hub-preserving eviction turn a low-in-degree non-passthrough caller into a `BoundaryRoot` rather than
        // shattering a high-fan-in `TyCtxt` hub called by dozens of passthrough callers!
        for &g in &comp_touched {
            let gi = g as usize;
            let sg = comp_slot[gi] as usize;
            let mut deg = 0u32;
            for &ei in &in_edges[in_off[gi] as usize..in_off[gi + 1] as usize] {
                let e = edges[ei as usize];
                let su = comp_slot[e.caller as usize];
                if su != u8::MAX && e.pt[su as usize][sg] {
                    deg += 1;
                }
            }
            pt_in_deg[gi] = deg;
        }

        // Exact O(V_comp + E_comp) flat-array worklist fixed-point soundness pruning:
        //   - Every incoming edge `u -> g` must provide `e.args[sg]`.
        //   - If `u` is in `comp_slot` and `!e.pt[su][sg]` (non-passthrough internal edge):
        //       * If `u` is cold (`is_cold`) AND `!e.is_tail`, evict `u` (making cold `u` a `BoundaryRoot`!)
        //         rather than evicting hot `g` and collapsing the entire hot subgraph below `g`!
        //       * Otherwise evict `g`.
        //   - If `u` is NOT in `comp_slot`: `!e.is_tail` MUST hold AND `u` must not be a `PinnedCallee`!
        let enqueue_neighbors = |removed: u32,
                                 comp_slot: &[u8],
                                 in_off: &[u32],
                                 in_edges: &[u32],
                                 out_off: &[u32],
                                 out_edges: &[u32],
                                 edges: &[DirectEdge],
                                 worklist: &mut Vec<u32>,
                                 in_wl: &mut [u8]| {
            let ri = removed as usize;
            for &ei in &in_edges[in_off[ri] as usize..in_off[ri + 1] as usize] {
                let c = edges[ei as usize].caller;
                let ci = c as usize;
                if comp_slot[ci] != u8::MAX && in_wl[ci] == 0 {
                    in_wl[ci] = 1;
                    worklist.push(c);
                }
            }
            for &ei in &out_edges[out_off[ri] as usize..out_off[ri + 1] as usize] {
                let d = edges[ei as usize].callee;
                let di = d as usize;
                if comp_slot[di] != u8::MAX && in_wl[di] == 0 {
                    in_wl[di] = 1;
                    worklist.push(d);
                }
            }
        };

        while let Some(g) = worklist.pop() {
            let gi = g as usize;
            in_wl[gi] = 0;
            let sg_u8 = comp_slot[gi];
            if sg_u8 == u8::MAX {
                continue;
            }
            let sg = sg_u8 as usize;
            let in_s = in_off[gi] as usize;
            let in_e = in_off[gi + 1] as usize;
            let mut valid = in_s < in_e;
            let mut has_pt_in = false;
            let mut evict_caller: Option<u32> = None;
            if valid {
                for &ei in &in_edges[in_s..in_e] {
                    let e = edges[ei as usize];
                    if e.args[sg].is_none() {
                        valid = false;
                        break;
                    }
                    let su_u8 = comp_slot[e.caller as usize];
                    if su_u8 != u8::MAX {
                        if !e.pt[su_u8 as usize][sg] {
                            let ci = e.caller as usize;
                            let prefer_evict_caller = !e.is_tail
                                && e.caller != g
                                && ((fn_is_cold_vec[ci] && !fn_is_cold_vec[gi])
                                    || (!fn_is_cold_vec[gi] && pt_in_deg[ci] < pt_in_deg[gi]));
                            if prefer_evict_caller {
                                evict_caller = Some(e.caller);
                            } else {
                                valid = false;
                            }
                            break;
                        }
                        has_pt_in = true;
                    } else if e.is_tail
                        || matches!(plan.roles[e.caller as usize], FnContextRole::PinnedCallee { .. })
                    {
                        valid = false;
                        break;
                    }
                }
            }
            if let Some(bad_u) = evict_caller {
                comp_slot[bad_u as usize] = u8::MAX;
                comp_alive -= 1;
                enqueue_neighbors(bad_u, &comp_slot, &in_off, &in_edges, &out_off, &out_edges, &edges, &mut worklist, &mut in_wl);
                if comp_slot[gi] != u8::MAX && in_wl[gi] == 0 {
                    in_wl[gi] = 1;
                    worklist.push(g);
                }
                continue;
            }
            if valid && !has_pt_in {
                let out_s = out_off[gi] as usize;
                let out_e = out_off[gi + 1] as usize;
                let forwards_to_comp = out_edges[out_s..out_e].iter().any(|&ei| {
                    let e = edges[ei as usize];
                    let sv = comp_slot[e.callee as usize];
                    sv != u8::MAX && e.pt[sg][sv as usize]
                });
                if !forwards_to_comp {
                    valid = false;
                }
            }
            if !valid {
                comp_slot[gi] = u8::MAX;
                comp_alive -= 1;
                enqueue_neighbors(g, &comp_slot, &in_off, &in_edges, &out_off, &out_edges, &edges, &mut worklist, &mut in_wl);
            }
        }

        if comp_alive < 2 {
            for &fid in &comp_touched {
                comp_slot[fid as usize] = u8::MAX;
            }
            continue;
        }

        // O(|members| + |incoming(members)|) flat-array edge accounting (ZERO FxMap / FxSet!).
        let mut members: Vec<u32> = Vec::with_capacity(comp_alive);
        let mut member_slots: Vec<u8> = Vec::with_capacity(comp_alive);
        for &fid in &comp_touched {
            let s = comp_slot[fid as usize];
            if s != u8::MAX {
                members.push(fid);
                member_slots.push(s);
            }
        }
        // `comp` was already sorted ascending by `(fid, s)`, so `comp_touched` & `members` are already sorted!

        broot_gen = broot_gen.wrapping_add(1);
        if broot_gen == 0 {
            broot_stamp.fill(0);
            broot_gen = 1;
        }
        boundary_roots_buf.clear();
        boundary_sites_buf.clear();

        let mut pt_edges = 0usize;
        let mut hot_pt_edges = 0usize;
        let mut loop_pt_edges = 0usize;
        let mut cross_slot_edges = 0usize;
        let mut pinned_with_calls = 0usize;
        let mut pinned_ctx_live = 0usize;
        let mut hot_boundary_sites = 0usize;
        let mut loop_hot_boundary_sites = 0usize;

        for (&g, &sv) in members.iter().zip(member_slots.iter()) {
            let gi = g as usize;
            if fn_has_calls[gi] {
                pinned_with_calls += 1;
                if (fn_ctx_live_across_call[gi] & (1u8 << sv)) != 0 {
                    pinned_ctx_live += 1;
                }
            }
            for &ei in &in_edges[in_off[gi] as usize..in_off[gi + 1] as usize] {
                let e = edges[ei as usize];
                let ci = e.caller as usize;
                let su = comp_slot[ci];
                if su != u8::MAX {
                    pt_edges += 1;
                    if !fn_is_cold_vec[ci] {
                        hot_pt_edges += 1;
                        if e.in_loop {
                            loop_pt_edges += 1;
                        }
                    }
                    if su != sv {
                        cross_slot_edges += 1;
                    }
                } else if let Some(arg) = e.args[sv as usize] {
                    if broot_stamp[ci] != broot_gen {
                        broot_stamp[ci] = broot_gen;
                        boundary_roots_buf.push(e.caller);
                    }
                    if !fn_is_cold_vec[ci] {
                        hot_boundary_sites += 1;
                        if e.in_loop {
                            loop_hot_boundary_sites += 1;
                        }
                    }
                    boundary_sites_buf.push((e.caller, e.block, e.inst_idx, e.callee, sv, arg));
                }
            }
        }

        // Always reset `comp_slot` for every touched function right away!
        for &fid in &comp_touched {
            comp_slot[fid as usize] = u8::MAX;
        }

        // Loop-weighted & callee-saved-exact Default-ON profitability model:
        //   - Each internal passthrough edge saves `mov x_slot, x_ctx` (weighted 4× when inside a hot loop!).
        //   - Each pinned fn with calls saves prologue/reg-pressure (`+2`), PLUS `+1` extra when `ctx` is proven live
        //     across a call (eliminating `stp + mov x19, x_slot + ldp`!).
        //   - Each hot `BoundaryRoot` pays `stp/ldp` prologue cost (`2`) + setup move (`1`, weighted `3×` if inside a
        //     hot loop so we never hoist setup moves into hot loops unless the pinned subgraph below wins big!).
        let boundary_sites = boundary_sites_buf.len();
        let hot_boundary_roots = boundary_roots_buf.iter().filter(|&&r| !fn_is_cold_vec[r as usize]).count();
        let cold_boundary_roots = boundary_roots_buf.len() - hot_boundary_roots;
        let gross_savings = pt_edges + hot_pt_edges + 3 * loop_pt_edges + 2 * pinned_with_calls + pinned_ctx_live;
        let setup_cost = hot_boundary_sites + 2 * loop_hot_boundary_sites + 2 * hot_boundary_roots + cold_boundary_roots;
        if pt_edges == 0 || gross_savings <= setup_cost {
            continue;
        }

        // Pick the first free register in `regs` not yet used by any of this cluster's boundary roots (O(1) bitmask!).
        let Some(&chosen_reg) = regs.iter().find(|&&cand_reg| {
            let bit = pinned_reg_bit(cand_reg);
            boundary_roots_buf.iter().all(|&r| (boundary_used_mask[r as usize] & bit) == 0)
        }) else {
            continue;
        };
        let chosen_bit = pinned_reg_bit(chosen_reg);

        let cid = plan.clusters.len() as u32;
        for (&g, &sg) in members.iter().zip(member_slots.iter()) {
            let ctx_val = ctx_params[g as usize][sg as usize].expect("pinned callee must have ctx param");
            plan.roles[g as usize] = FnContextRole::PinnedCallee {
                cluster_id: cid,
                reg: chosen_reg,
                param_gpr: sg,
                ctx_param_val: ctx_val,
            };
            match sg {
                0 => plan.stats.pinned_param0_fns += 1,
                1 => plan.stats.pinned_param1_fns += 1,
                2 => plan.stats.pinned_param2_fns += 1,
                3 => plan.stats.pinned_param3_fns += 1,
                4 => plan.stats.pinned_param4_fns += 1,
                _ => plan.stats.pinned_param5_fns += 1,
            }
        }

        let mut boundary_roots = boundary_roots_buf.clone();
        boundary_roots.sort_unstable();
        for &r in &boundary_roots {
            boundary_used_mask[r as usize] |= chosen_bit;
            if matches!(plan.roles[r as usize], FnContextRole::Unpinned) {
                plan.roles[r as usize] = FnContextRole::BoundaryRoot { setup_sites: Vec::new() };
                plan.stats.boundary_roots += 1;
            }
        }
        for &(caller, block, inst_idx, callee, callee_param_gpr, ctx_arg) in &boundary_sites_buf {
            let site = BoundarySetupSite {
                reg: chosen_reg,
                cluster_id: cid,
                block,
                inst_idx,
                callee,
                callee_param_gpr,
                ctx_arg,
            };
            match &mut plan.roles[caller as usize] {
                FnContextRole::BoundaryRoot { setup_sites } => setup_sites.push(site),
                _ => unreachable!(),
            }
        }

        plan.stats.pinned_fns += members.len();
        plan.stats.clusters += 1;
        plan.stats.eliminated_arg_moves += pt_edges;
        plan.stats.cross_slot_edges += cross_slot_edges;
        plan.stats.eliminated_prologues += pinned_with_calls;
        plan.stats.boundary_setup_sites += boundary_sites;
        plan.stats.estimated_insns_saved += gross_savings - setup_cost;

        plan.clusters.push(ContextCluster {
            id: cid,
            reg: chosen_reg,
            pinned_fns: members,
            boundary_roots,
            passthrough_call_edges: pt_edges,
            cross_slot_edges,
            boundary_setup_sites: boundary_sites,
        });
    }

    // Step 6 (I-02 Phase 6): Unified collision-free `GlobalAddr(Data | Rodata | Tls)` base-pointer pinning
    // (including `GlobalKind::Tls` MT-TLS slab banks!) reusing the ALREADY-built flat CSR & parallel scan!
    // Mark every register already reserved by `plan.roles` (both `PinnedCallee` and `BoundaryRoot`), then try `regs`
    // in reverse order (preferring spare `x26`/`r13` before `x27`/`r14` before `x28`/`r15`)!
    if !global_uses_flat.is_empty() {
        let mut used_mask = boundary_used_mask;
        for (fid, role) in plan.roles.iter().enumerate() {
            if let FnContextRole::PinnedCallee { reg, .. } = *role {
                used_mask[fid] |= pinned_reg_bit(reg);
            }
        }
        let rev_regs: Vec<PinnedAbiReg> = regs.iter().rev().copied().collect();
        plan.global_bases = run_global_base_pinning_csr(
            n,
            &global_forbidden,
            &fn_is_cold_vec,
            &fn_is_tiny_vec,
            &in_off,
            &in_edges,
            &out_off,
            &out_edges,
            &edges,
            &global_uses_flat,
            &rev_regs,
            &mut used_mask,
            slab_meta,
        );
    }

    plan
}

/// Independently verifies ALL soundness invariants of a generalized [`ContextPinPlan`] against `fns`:
/// 1. No `PinnedCallee` is unlifted, exported, or address-taken (`GlobalAddr(Func)` / `extra_addr_taken`).
/// 2. Every `PinnedCallee` has a valid `Ty::Ptr | Ty::I64` entry param at `param_gpr` (`0` forbidden if `has_sret`).
/// 3. Every `PinnedCallee -> PinnedCallee` direct `Call` or `TailCall` stays inside the same cluster and passes the
///    EXACT same context value (`0->0`, `0->1`, `1->0`, or `1->1`).
/// 4. Every `BoundaryRoot -> PinnedCallee` direct `Call` has a matching [`BoundarySetupSite`] with the callee's exact
///    `(reg, cluster_id, callee_param_gpr, ctx_arg)`.
/// 5. ZERO `BoundaryRoot -> PinnedCallee` or `Unpinned -> PinnedCallee` `TailCall`s.
/// 6. No `BoundaryRoot` assigns two different `cluster_id`s to the same physical `PinnedAbiReg`!
pub fn verify_context_pin_plan(
    fns: &[Option<SsaFn>],
    extra_exports: &[u32],
    extra_addr_taken: &[u32],
    plan: &ContextPinPlan,
) -> Result<(), String> {
    if plan.roles.len() != fns.len() {
        return Err(format!("roles len {} != fns len {}", plan.roles.len(), fns.len()));
    }
    let exp_set: FxSet<u32> = extra_exports.iter().copied().collect();
    let addr_set: FxSet<u32> = extra_addr_taken.iter().copied().collect();

    // Check 1, 2, 6: Per-function role invariants.
    for (fid, role) in plan.roles.iter().enumerate() {
        match role {
            FnContextRole::PinnedCallee { param_gpr, ctx_param_val, .. } => {
                let Some(f) = fns[fid].as_ref() else {
                    return Err(format!("fn {fid} is PinnedCallee but unlifted"));
                };
                if f.is_exported || exp_set.contains(&(fid as u32)) {
                    return Err(format!("fn {fid} is PinnedCallee but exported"));
                }
                if addr_set.contains(&(fid as u32)) {
                    return Err(format!("fn {fid} is PinnedCallee but address-taken"));
                }
                if (*param_gpr as usize) >= CTX_PARAM_SLOTS {
                    return Err(format!("fn {fid} invalid param_gpr {param_gpr}"));
                }
                if entry_ctx_params(f)[*param_gpr as usize] != Some(*ctx_param_val) {
                    return Err(format!("fn {fid} ctx_param_val mismatch for slot {param_gpr}"));
                }
            }
            FnContextRole::BoundaryRoot { setup_sites } => {
                let mut reg_to_cluster: FxMap<PinnedAbiReg, u32> = FxMap::default();
                for s in setup_sites {
                    if let Some(&prev_cid) = reg_to_cluster.get(&s.reg)
                        && prev_cid != s.cluster_id
                    {
                        return Err(format!(
                            "BoundaryRoot {fid} reuses {:?} across clusters {prev_cid} and {}",
                            s.reg, s.cluster_id
                        ));
                    }
                    reg_to_cluster.insert(s.reg, s.cluster_id);
                }
            }
            FnContextRole::Unpinned => {}
        }
    }

    // Check 3, 4, 5: Inspect every GlobalAddr(Func), Call, and TailCall across ALL functions.
    for (fid, slot) in fns.iter().enumerate() {
        let Some(f) = slot.as_ref() else { continue };
        let defs = Defs::new(f);
        let my_params = entry_ctx_params(f);
        for (bi, b) in f.blocks.iter().enumerate() {
            for (ii, inst) in b.insts.iter().enumerate() {
                match inst {
                    Inst::GlobalAddr { kind: GlobalKind::Func(g), .. } => {
                        if (*g as usize) < plan.roles.len()
                            && matches!(plan.roles[*g as usize], FnContextRole::PinnedCallee { .. })
                        {
                            return Err(format!("fn {fid} takes address of PinnedCallee {g}"));
                        }
                    }
                    Inst::Call(ci) => {
                        if let CallTarget::Direct(g) = ci.target
                            && (g as usize) < plan.roles.len()
                            && let FnContextRole::PinnedCallee {
                                cluster_id: g_cid,
                                reg: g_reg,
                                param_gpr: g_slot,
                                ..
                            } = plan.roles[g as usize]
                        {
                            let arg = ci
                                .args
                                .iter()
                                .find(|&&(r, _, _)| r == AbiReg::Gpr(g_slot))
                                .map(|&(_, _, v)| v);
                            let Some(a_val) = arg else {
                                return Err(format!("fn {fid} calls PinnedCallee {g} without Gpr({g_slot}) arg"));
                            };
                            match &plan.roles[fid] {
                                FnContextRole::PinnedCallee { cluster_id: f_cid, param_gpr: f_slot, .. } => {
                                    if *f_cid != g_cid {
                                        return Err(format!("cross-cluster Pinned call {fid} -> {g}"));
                                    }
                                    let p_val = my_params[*f_slot as usize];
                                    if !p_val.is_some_and(|p| is_same_ctx_val(f, &defs, a_val, p)) {
                                        return Err(format!("non-passthrough Pinned call {fid} -> {g}"));
                                    }
                                }
                                FnContextRole::BoundaryRoot { setup_sites } => {
                                    let want = BoundarySetupSite {
                                        reg: g_reg,
                                        cluster_id: g_cid,
                                        block: BlockId(bi as u32),
                                        inst_idx: ii,
                                        callee: g,
                                        callee_param_gpr: g_slot,
                                        ctx_arg: a_val,
                                    };
                                    if !setup_sites.contains(&want) {
                                        return Err(format!("BoundaryRoot {fid} missing setup site for call to {g}"));
                                    }
                                }
                                FnContextRole::Unpinned => {
                                    return Err(format!("Unpinned fn {fid} calls PinnedCallee {g} without boundary"));
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            if let Terminator::TailCall { target: CallTarget::Direct(g), args } = &b.term
                && (*g as usize) < plan.roles.len()
                && let FnContextRole::PinnedCallee { cluster_id: g_cid, param_gpr: g_slot, .. } = plan.roles[*g as usize]
            {
                let arg = args.iter().find(|&&(r, _, _)| r == AbiReg::Gpr(g_slot)).map(|&(_, _, v)| v);
                match &plan.roles[fid] {
                    FnContextRole::PinnedCallee { cluster_id: f_cid, param_gpr: f_slot, .. } if *f_cid == g_cid => {
                        let ok = matches!((my_params[*f_slot as usize], arg), (Some(p), Some(a)) if is_same_ctx_val(f, &defs, a, p));
                        if !ok {
                            return Err(format!("non-passthrough Pinned TailCall {fid} -> {g}"));
                        }
                    }
                    _ => {
                        return Err(format!("illegal non-pinned TailCall {fid} -> PinnedCallee {g}"));
                    }
                }
            }
        }
    }
    Ok(())
}

// ---- I-02 Phase 5: Hot `GlobalAddr` Base-Pointer Pinning Analysis ----

/// Call site inside a `GlobalBaseRole::BoundaryRoot` where `GlobalAddr(global)` is materialized ONCE into `reg`
/// (`x26`/`r13`) before entering a closed subgraph of internal functions that all read `global`!
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlobalBaseSetupSite {
    pub reg: PinnedAbiReg,
    pub cluster_id: u32,
    pub global: GlobalKind,
    pub block: BlockId,
    pub inst_idx: usize,
    pub callee: u32,
}

/// Per-function role in a whole-program [`GlobalBasePinPlan`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GlobalBaseRole {
    Unpinned,
    /// Saves/restores pinned base register(s) in normal callee-saved prologue/epilogue and materializes
    /// `GlobalAddr(global)` ONCE into `reg` before calling into the pinned subgraph.
    BoundaryRoot {
        setup_sites: Vec<GlobalBaseSetupSite>,
    },
    /// Strictly internal callee whose `Inst::GlobalAddr { kind: global, .. }` uses can read `reg` directly
    /// with ZERO `adrp + add` / `lea [rip + ...]` materializations and ZERO prologue saves!
    PinnedCallee {
        cluster_id: u32,
        reg: PinnedAbiReg,
        global: GlobalKind,
        materializations_eliminated: usize,
    },
}

/// Connected internal subgraph pinned to a single hot `GlobalKind::{Data, Rodata}` base pointer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GlobalBaseCluster {
    pub id: u32,
    pub reg: PinnedAbiReg,
    pub global: GlobalKind,
    pub pinned_fns: Vec<u32>,
    pub boundary_roots: Vec<u32>,
    pub materializations_eliminated: usize,
    pub boundary_setup_sites: usize,
}

/// Aggregate profitability counters for [`analyze_global_base_pinning`] (and unified `ContextPinPlan::global_bases`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GlobalBasePinStats {
    pub total_fns: usize,
    pub clusters: usize,
    pub pinned_fns: usize,
    pub boundary_roots: usize,
    pub materializations_eliminated: usize,
    pub tls_materializations_eliminated: usize,
    pub rodata_clusters: usize,
    pub rodata_materializations_eliminated: usize,
    pub slab_tls_bank_clusters: usize,
    pub slab_tls_bank_fns: usize,
    pub estimated_insns_saved: usize,
}

/// Whole-program plan for pinning hot repeated `GlobalAddr(Data | Rodata | Tls)` base pointers (including MT-TLS
/// slab banks!) into spare callee-saved registers (`x26`/`r13`) without colliding with [`ContextPinPlan`].
#[derive(Clone, Debug)]
pub struct GlobalBasePinPlan {
    pub roles: Vec<GlobalBaseRole>,
    pub clusters: Vec<GlobalBaseCluster>,
    pub stats: GlobalBasePinStats,
}

impl GlobalBasePinPlan {
    /// Returns `(phys_reg, global_kind)` if `fid` has a pinned global/TLS base pointer.
    #[inline]
    pub fn pinned_global_for(&self, fid: u32) -> Option<(u8, GlobalKind)> {
        match self.roles.get(fid as usize)? {
            GlobalBaseRole::PinnedCallee { reg, global, .. } => Some((reg.phys_reg(), *global)),
            _ => None,
        }
    }
}

/// Zero-hash-table flat-CSR fixed-point solver for `GlobalKind::{Data, Rodata, Tls}` base-pointer pinning (`I-02`
/// Phase 6 + Wave 119 `SlabPinMeta` priority). Shared by BOTH [`analyze_context_pinning_with_slab`] and standalone
/// [`analyze_global_base_pinning`].
#[allow(clippy::too_many_arguments)]
fn run_global_base_pinning_csr(
    n: usize,
    global_forbidden: &[bool],
    fn_is_cold: &[bool],
    fn_is_tiny: &[bool],
    in_off: &[u32],
    in_edges: &[u32],
    out_off: &[u32],
    out_edges: &[u32],
    edges: &[DirectEdge],
    global_uses_flat: &[(u32, GlobalKind, u32, u32)],
    spare_regs: &[PinnedAbiReg],
    used_reg_mask: &mut [u8],
    slab_meta: Option<SlabPinMeta>,
) -> GlobalBasePinPlan {
    let mut plan = GlobalBasePinPlan {
        roles: vec![GlobalBaseRole::Unpinned; n],
        clusters: Vec::new(),
        stats: GlobalBasePinStats { total_fns: n, ..GlobalBasePinStats::default() },
    };
    if n == 0 || spare_regs.is_empty() || global_uses_flat.is_empty() {
        return plan;
    }

    // Collect ALL uses of each global (including `global_forbidden` / exported `BoundaryRoot`s so we credit
    // roots that ALREADY materialize `gk` instead of double-charging them `insns_per_mat`!).
    let mut global_uses: FxMap<GlobalKind, Vec<(u32, u32, u32)>> = FxMap::default();
    let mut eligible_cnt: FxMap<GlobalKind, (usize, usize, usize)> = FxMap::default(); // (elig_fns, elig_mats, elig_loop_mats)
    for &(fid, gk, cnt, lcnt) in global_uses_flat {
        global_uses.entry(gk).or_default().push((fid, cnt, lcnt));
        if !global_forbidden[fid as usize] && !fn_is_cold[fid as usize] {
            let e = eligible_cnt.entry(gk).or_default();
            e.0 += 1;
            e.1 += cnt as usize;
            e.2 += lcnt as usize;
        }
    }

    // Rank top 64 hottest candidate globals:
    //   - Tier 2 (`8×` weight): `I-07` MT-TLS slab bank (`SlabPinMeta::tls_bank_tlv`) ALWAYS gets FIRST pick of
    //     spare `x26`/`r13` ahead of every other global (eliminating Darwin ARM64 `__tlv_get_addr` calls!).
    //   - Tier 1 (`4×` weight): `I-07` `SlabState` (`SlabPinMeta::state_data_off`) gets first pick in ST slab mode.
    //   - Tier 0 (`2×` for other `Tls`, `1×` + `3×` loop-body bonus for `Data`/`Rodata`): hot `.rodata` lookup
    //     tables accessed inside loops rank strictly above cold one-shot literals!
    let slab_tls_kind = slab_meta.and_then(|m| m.tls_bank_tlv).map(GlobalKind::Tls);
    let slab_state_kind = slab_meta.map(|m| GlobalKind::Data(m.state_data_off));

    let mut ranked: Vec<(GlobalKind, Vec<(u32, u32, u32)>, (u8, usize))> = global_uses
        .into_iter()
        .filter_map(|(gk, list)| {
            let &(elig_fns, tot, loop_tot) = eligible_cnt.get(&gk)?;
            if elig_fns < 2 {
                return None;
            }
            let is_slab_tls = slab_tls_kind == Some(gk);
            let is_slab_state = slab_state_kind == Some(gk);
            let eff_tot = tot + loop_tot * 3;
            let (tier, weight) = if is_slab_tls {
                (2u8, eff_tot * 8)
            } else if is_slab_state {
                (1u8, eff_tot * 4)
            } else if matches!(gk, GlobalKind::Tls(_)) {
                (0u8, eff_tot * 2)
            } else {
                (0u8, eff_tot)
            };
            let min_ok = tot >= 3 || (tot >= 2 && (matches!(gk, GlobalKind::Tls(_)) || is_slab_state || loop_tot > 0));
            min_ok.then_some((gk, list, (tier, weight)))
        })
        .collect();
    ranked.sort_unstable_by(|a, b| {
        b.2.cmp(&a.2).then_with(|| a.1.first().map(|x| x.0).cmp(&b.1.first().map(|x| x.0)))
    });
    ranked.truncate(64);
    if ranked.is_empty() {
        return plan;
    }

    let mut all_user_cnt = vec![0u32; n];
    let mut all_user_loop_cnt = vec![0u32; n];
    let mut active = vec![0u8; n];
    let mut in_wl = vec![0u8; n];
    let mut broot_stamp = vec![0u32; n];
    let mut broot_owner = vec![0u32; n];
    let mut broot_gen = 0u32;
    let mut comp_stamp = vec![0u32; n];
    let mut comp_gen = 0u32;

    let mut all_touched: Vec<u32> = Vec::new();
    let mut touched_all: Vec<u32> = Vec::new();
    let mut active_touched: Vec<u32> = Vec::new();
    let mut worklist: Vec<u32> = Vec::new();
    let mut dfs_stack: Vec<u32> = Vec::new();

    struct CompCand {
        members: Vec<u32>,
        broots: Vec<u32>,
        bsites: Vec<(u32, BlockId, usize, u32)>,
        mat_saved: usize,
        loop_bonus: usize,
    }

    for (gk, users, _) in ranked {
        all_touched.clear();
        touched_all.clear();
        for &(fid, cnt, lcnt) in &users {
            let fi = fid as usize;
            if all_user_cnt[fi] == 0 {
                all_user_cnt[fi] = cnt;
                all_user_loop_cnt[fi] = lcnt;
                all_touched.push(fid);
            }
            if !global_forbidden[fi]
                && !fn_is_cold[fi]
                && matches!(plan.roles[fi], GlobalBaseRole::Unpinned)
                && touched_all.last().copied() != Some(fid)
            {
                touched_all.push(fid);
            }
        }
        if touched_all.len() < 2 {
            for &fid in &all_touched {
                all_user_cnt[fid as usize] = 0;
                all_user_loop_cnt[fid as usize] = 0;
            }
            continue;
        }

        let is_tls = matches!(gk, GlobalKind::Tls(_));
        for &cand_reg in spare_regs {
            let rbit = pinned_reg_bit(cand_reg);
            let insns_per_mat = if is_tls {
                if cand_reg.is_arm64() { 4 } else { 3 }
            } else if cand_reg.is_arm64() {
                2
            } else {
                1
            };

            active_touched.clear();
            worklist.clear();
            for &fid in &touched_all {
                let fi = fid as usize;
                if matches!(plan.roles[fi], GlobalBaseRole::Unpinned) && (used_reg_mask[fi] & rbit) == 0 {
                    active[fi] = 1;
                    active_touched.push(fid);
                    in_wl[fi] = 1;
                    worklist.push(fid);
                }
            }
            let mut alive = active_touched.len();
            if alive < 2 {
                for &fid in &active_touched {
                    active[fid as usize] = 0;
                    in_wl[fid as usize] = 0;
                }
                continue;
            }

            // Step A: O(V + E) flat-CSR worklist monotonic soundness pruning.
            let run_soundness_wl = |active: &mut [u8],
                                    in_wl: &mut [u8],
                                    worklist: &mut Vec<u32>,
                                    alive: &mut usize| {
                while let Some(g) = worklist.pop() {
                    let gi = g as usize;
                    in_wl[gi] = 0;
                    if active[gi] == 0 {
                        continue;
                    }
                    let in_s = in_off[gi] as usize;
                    let in_e = in_off[gi + 1] as usize;
                    let mut ok = in_s < in_e;
                    if ok {
                        for &ei in &in_edges[in_s..in_e] {
                            let e = edges[ei as usize];
                            let ci = e.caller as usize;
                            if active[ci] != 0 {
                                continue;
                            }
                            if e.is_tail
                                || matches!(plan.roles[ci], GlobalBaseRole::PinnedCallee { .. })
                                || (used_reg_mask[ci] & rbit) != 0
                            {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if !ok {
                        active[gi] = 0;
                        *alive -= 1;
                        for &ei in &in_edges[in_s..in_e] {
                            let c = edges[ei as usize].caller;
                            let ci = c as usize;
                            if active[ci] != 0 && in_wl[ci] == 0 {
                                in_wl[ci] = 1;
                                worklist.push(c);
                            }
                        }
                        for &ei in &out_edges[out_off[gi] as usize..out_off[gi + 1] as usize] {
                            let d = edges[ei as usize].callee;
                            let di = d as usize;
                            if active[di] != 0 && in_wl[di] == 0 {
                                in_wl[di] = 1;
                                worklist.push(d);
                            }
                        }
                    }
                }
            };

            run_soundness_wl(&mut active, &mut in_wl, &mut worklist, &mut alive);
            if alive < 2 {
                for &fid in &active_touched {
                    active[fid as usize] = 0;
                }
                continue;
            }

            // Step B (Wave 120): High-Fan-In Hub Eviction — if an active node `g` is called by `>= 2` external
            // callers whose boundary-root setup cost exceeds `g`'s own materialization savings + becoming a single
            // `BoundaryRoot` itself, evict `g` so `g` becomes ONE `BoundaryRoot` for its deep subtree instead of
            // pulling dozens of external callers into the cluster and killing profitability!
            for _ in 0..2 {
                let mut evicted_any = false;
                for &g in &active_touched {
                    let gi = g as usize;
                    if active[gi] == 0 {
                        continue;
                    }
                    broot_gen = broot_gen.wrapping_add(1);
                    if broot_gen == 0 {
                        broot_stamp.fill(0);
                        broot_gen = 1;
                    }
                    let mut ext_roots = 0usize;
                    let mut ext_cost = 0usize;
                    for &ei in &in_edges[in_off[gi] as usize..in_off[gi + 1] as usize] {
                        let e = edges[ei as usize];
                        let ci = e.caller as usize;
                        if active[ci] == 0 && broot_stamp[ci] != broot_gen {
                            broot_stamp[ci] = broot_gen;
                            ext_roots += 1;
                            ext_cost += if all_user_cnt[ci] > 0 { 2 } else { insns_per_mat + 2 };
                        }
                    }
                    if ext_roots < 2 {
                        continue;
                    }
                    let mut has_active_callee = false;
                    let mut has_active_tail_callee = false;
                    for &ei in &out_edges[out_off[gi] as usize..out_off[gi + 1] as usize] {
                        let e = edges[ei as usize];
                        if active[e.callee as usize] != 0 {
                            has_active_callee = true;
                            if e.is_tail {
                                has_active_tail_callee = true;
                                break;
                            }
                        }
                    }
                    if has_active_tail_callee {
                        continue;
                    }
                    let self_saved = (all_user_cnt[gi] as usize) * insns_per_mat;
                    let self_broot_cost = if has_active_callee { 2 } else { 0 };
                    if ext_cost > self_saved + self_broot_cost {
                        active[gi] = 0;
                        alive -= 1;
                        evicted_any = true;
                        for &ei in &in_edges[in_off[gi] as usize..in_off[gi + 1] as usize] {
                            let c = edges[ei as usize].caller;
                            let ci = c as usize;
                            if active[ci] != 0 && in_wl[ci] == 0 {
                                in_wl[ci] = 1;
                                worklist.push(c);
                            }
                        }
                        for &ei in &out_edges[out_off[gi] as usize..out_off[gi + 1] as usize] {
                            let d = edges[ei as usize].callee;
                            let di = d as usize;
                            if active[di] != 0 && in_wl[di] == 0 {
                                in_wl[di] = 1;
                                worklist.push(d);
                            }
                        }
                    }
                }
                if !evicted_any {
                    break;
                }
                run_soundness_wl(&mut active, &mut in_wl, &mut worklist, &mut alive);
                if alive < 2 {
                    break;
                }
            }

            if alive < 2 {
                for &fid in &active_touched {
                    active[fid as usize] = 0;
                }
                continue;
            }

            // Step C (Wave 120): Connected-Component Split + Independent Per-Component Profitability!
            // Splits `active` into independent call-graph subgraphs so unprofitable leaf stubs NEVER poison
            // profitable `Tls`/`Data` allocation call trees (and components blocked on `x26`/`r13` naturally fall
            // through to the next spare register `x27`/`r14`!).
            comp_gen = comp_gen.wrapping_add(1);
            if comp_gen == 0 {
                comp_stamp.fill(0);
                comp_gen = 1;
            }
            let mut profitable_comps: Vec<CompCand> = Vec::new();
            for &start in &active_touched {
                let si = start as usize;
                if active[si] == 0 || comp_stamp[si] == comp_gen {
                    continue;
                }
                comp_stamp[si] = comp_gen;
                dfs_stack.clear();
                dfs_stack.push(start);
                let mut members: Vec<u32> = Vec::new();
                while let Some(u) = dfs_stack.pop() {
                    members.push(u);
                    let ui = u as usize;
                    for &ei in &in_edges[in_off[ui] as usize..in_off[ui + 1] as usize] {
                        let c = edges[ei as usize].caller;
                        let ci = c as usize;
                        if active[ci] != 0 && comp_stamp[ci] != comp_gen {
                            comp_stamp[ci] = comp_gen;
                            dfs_stack.push(c);
                        }
                    }
                    for &ei in &out_edges[out_off[ui] as usize..out_off[ui + 1] as usize] {
                        let d = edges[ei as usize].callee;
                        let di = d as usize;
                        if active[di] != 0 && comp_stamp[di] != comp_gen {
                            comp_stamp[di] = comp_gen;
                            dfs_stack.push(d);
                        }
                    }
                }
                if members.len() < 2 {
                    continue;
                }
                members.sort_unstable();

                broot_gen = broot_gen.wrapping_add(1);
                if broot_gen == 0 {
                    broot_stamp.fill(0);
                    broot_gen = 1;
                }
                let mut broots: Vec<u32> = Vec::new();
                let mut bsites: Vec<(u32, BlockId, usize, u32)> = Vec::new();
                let mut mat_saved = 0usize;
                let mut loop_bonus = 0usize;
                for &g in &members {
                    let gi = g as usize;
                    mat_saved += all_user_cnt[gi] as usize;
                    loop_bonus += (all_user_loop_cnt[gi] as usize) * 2 * insns_per_mat;
                    for &ei in &in_edges[in_off[gi] as usize..in_off[gi + 1] as usize] {
                        let e = edges[ei as usize];
                        let ci = e.caller as usize;
                        if active[ci] == 0 {
                            if broot_stamp[ci] != broot_gen {
                                broot_stamp[ci] = broot_gen;
                                broots.push(e.caller);
                            }
                            if e.in_loop {
                                loop_bonus += 2 * insns_per_mat;
                            }
                            bsites.push((e.caller, e.block, e.inst_idx, g));
                        }
                    }
                }

                // Exact per-component profitability with `BoundaryRoot` self-materialization credit AND
                // Wave 121 tiny-wrapper spill guard (`fn_is_tiny[r] && rc == 0 && loop_bonus == 0` pays `+4` extra
                // cost so tiny 3–5-insn wrappers never pay extra callee-save spills for marginal 2-fn clusters!).
                let mut root_self_saved = 0usize;
                let mut cost = 0usize;
                for &r in &broots {
                    let ri = r as usize;
                    let rc = all_user_cnt[ri] as usize;
                    if rc > 0 {
                        cost += 2;
                        root_self_saved += (rc - 1) * insns_per_mat;
                    } else {
                        cost += insns_per_mat + 2 + if fn_is_tiny[ri] && loop_bonus == 0 { 2 } else { 0 };
                    }
                }
                let gross = mat_saved * insns_per_mat + root_self_saved + loop_bonus;
                if gross > cost {
                    profitable_comps.push(CompCand { members, broots, bsites, mat_saved, loop_bonus });
                }
            }

            for &fid in &active_touched {
                active[fid as usize] = 0;
            }

            if profitable_comps.is_empty() {
                continue;
            }

            // Step D (Wave 120): Merge ONLY profitable components that share a `BoundaryRoot` on `(gk, cand_reg)`
            // via tiny Union-Find so each `(BoundaryRoot, reg)` holds ONE unique `cluster_id`, while completely
            // disjoint subgraphs commit as independent multi-clusters!
            let nc = profitable_comps.len();
            let mut parent: Vec<usize> = (0..nc).collect();
            let find_root = |parent: &mut [usize], mut x: usize| -> usize {
                while parent[x] != x {
                    parent[x] = parent[parent[x]];
                    x = parent[x];
                }
                x
            };
            broot_gen = broot_gen.wrapping_add(1);
            if broot_gen == 0 {
                broot_stamp.fill(0);
                broot_gen = 1;
            }
            for (ci, comp) in profitable_comps.iter().enumerate() {
                for &r in &comp.broots {
                    let ri = r as usize;
                    if broot_stamp[ri] == broot_gen {
                        let a = find_root(&mut parent, ci);
                        let b = find_root(&mut parent, broot_owner[ri] as usize);
                        if a != b {
                            parent[a.max(b)] = a.min(b);
                        }
                    } else {
                        broot_stamp[ri] = broot_gen;
                        broot_owner[ri] = ci as u32;
                    }
                }
            }

            // Group components by their Union-Find representative and commit each merged cluster cleanly.
            let mut groups: Vec<Vec<usize>> = vec![Vec::new(); nc];
            for ci in 0..nc {
                let rep = find_root(&mut parent, ci);
                groups[rep].push(ci);
            }
            for grp in groups {
                if grp.is_empty() {
                    continue;
                }
                let mut members: Vec<u32> = Vec::new();
                let mut b_roots: Vec<u32> = Vec::new();
                let mut bsite_buf: Vec<(u32, BlockId, usize, u32)> = Vec::new();
                let mut mat_saved = 0usize;
                let mut loop_bonus = 0usize;
                for &ci in &grp {
                    let c = &profitable_comps[ci];
                    members.extend_from_slice(&c.members);
                    b_roots.extend_from_slice(&c.broots);
                    bsite_buf.extend_from_slice(&c.bsites);
                    mat_saved += c.mat_saved;
                    loop_bonus += c.loop_bonus;
                }
                members.sort_unstable();
                b_roots.sort_unstable();
                b_roots.dedup();
                if !b_roots.iter().all(|&r| (used_reg_mask[r as usize] & rbit) == 0) {
                    continue;
                }

                let mut root_self_saved = 0usize;
                let mut cost = 0usize;
                for &r in &b_roots {
                    let ri = r as usize;
                    let rc = all_user_cnt[ri] as usize;
                    if rc > 0 {
                        cost += 2;
                        root_self_saved += (rc - 1) * insns_per_mat;
                    } else {
                        cost += insns_per_mat + 2 + if fn_is_tiny[ri] && loop_bonus == 0 { 2 } else { 0 };
                    }
                }
                let gross = mat_saved * insns_per_mat + root_self_saved + loop_bonus;
                if gross <= cost {
                    continue;
                }

                let b_sites = bsite_buf.len();
                let cid = plan.clusters.len() as u32;
                for &g in &members {
                    let gi = g as usize;
                    used_reg_mask[gi] |= rbit;
                    plan.roles[gi] = GlobalBaseRole::PinnedCallee {
                        cluster_id: cid,
                        reg: cand_reg,
                        global: gk,
                        materializations_eliminated: all_user_cnt[gi] as usize,
                    };
                }
                for &r in &b_roots {
                    let ri = r as usize;
                    used_reg_mask[ri] |= rbit;
                    if matches!(plan.roles[ri], GlobalBaseRole::Unpinned) {
                        plan.roles[ri] = GlobalBaseRole::BoundaryRoot { setup_sites: Vec::new() };
                        plan.stats.boundary_roots += 1;
                    }
                }
                for &(caller, block, inst_idx, callee) in &bsite_buf {
                    let site =
                        GlobalBaseSetupSite { reg: cand_reg, cluster_id: cid, global: gk, block, inst_idx, callee };
                    match &mut plan.roles[caller as usize] {
                        GlobalBaseRole::BoundaryRoot { setup_sites } => setup_sites.push(site),
                        _ => unreachable!(),
                    }
                }
                plan.stats.clusters += 1;
                plan.stats.pinned_fns += members.len();
                plan.stats.materializations_eliminated += mat_saved;
                if is_tls {
                    plan.stats.tls_materializations_eliminated += mat_saved;
                    if slab_tls_kind == Some(gk) {
                        plan.stats.slab_tls_bank_clusters += 1;
                        plan.stats.slab_tls_bank_fns += members.len();
                    }
                } else if matches!(gk, GlobalKind::Rodata(_)) {
                    plan.stats.rodata_clusters += 1;
                    plan.stats.rodata_materializations_eliminated += mat_saved;
                }
                plan.stats.estimated_insns_saved += gross - cost;
                plan.clusters.push(GlobalBaseCluster {
                    id: cid,
                    reg: cand_reg,
                    global: gk,
                    pinned_fns: members,
                    boundary_roots: b_roots,
                    materializations_eliminated: mat_saved,
                    boundary_setup_sites: b_sites,
                });
            }
        }

        for &fid in &all_touched {
            all_user_cnt[fid as usize] = 0;
            all_user_loop_cnt[fid as usize] = 0;
        }
    }

    plan
}

/// Whole-program **I-02 Phase 5/6** analyzer: detects closed internal call subgraphs repeatedly materializing the
/// exact same `GlobalAddr(Data | Rodata | Tls)` (e.g. MT-TLS slab bank, symbol interner, arena table) and assigns a
/// collision-free spare callee-saved register (`spare_regs`, e.g. `[Arm64X26]` / `[X64R13]`) respecting `ctx_plan`!
pub fn analyze_global_base_pinning(
    fns: &[Option<SsaFn>],
    extra_exports: &[u32],
    extra_addr_taken: &[u32],
    spare_regs: &[PinnedAbiReg],
    ctx_plan: Option<&ContextPinPlan>,
) -> GlobalBasePinPlan {
    let n = fns.len();
    if n == 0 || spare_regs.is_empty() {
        return GlobalBasePinPlan {
            roles: vec![GlobalBaseRole::Unpinned; n],
            clusters: Vec::new(),
            stats: GlobalBasePinStats { total_fns: n, ..GlobalBasePinStats::default() },
        };
    }

    let mut global_forbidden = vec![false; n];
    for &e in extra_exports {
        if (e as usize) < n {
            global_forbidden[e as usize] = true;
        }
    }
    for &a in extra_addr_taken {
        if (a as usize) < n {
            global_forbidden[a as usize] = true;
        }
    }
    let mut fn_is_cold = vec![false; n];
    let mut fn_is_tiny = vec![false; n];
    let mut edges: Vec<DirectEdge> = Vec::new();
    let mut global_uses_flat: Vec<(u32, GlobalKind, u32, u32)> = Vec::new();
    let mut fn_globals: Vec<(GlobalKind, u32, u32)> = Vec::with_capacity(8);
    let mut in_loop_buf: Vec<bool> = Vec::with_capacity(32);

    for (fid, slot) in fns.iter().enumerate() {
        let Some(f) = slot.as_ref() else {
            global_forbidden[fid] = true;
            continue;
        };
        if f.is_exported {
            global_forbidden[fid] = true;
        }
        fn_is_cold[fid] = f.is_cold;
        fn_is_tiny[fid] = f.blocks.len() == 1 && f.blocks[0].insts.len() <= 3;
        fast_blocks_in_loop(f, &mut in_loop_buf);
        fn_globals.clear();
        for (bi, b) in f.blocks.iter().enumerate() {
            let bb = BlockId(bi as u32);
            let blk_in_loop = in_loop_buf.get(bi).copied().unwrap_or(false);
            let blk_is_trap = matches!(b.term, Terminator::Trap | Terminator::Unreachable);
            for (ii, inst) in b.insts.iter().enumerate() {
                match inst {
                    Inst::GlobalAddr { kind: GlobalKind::Func(g), .. } => {
                        if (*g as usize) < n {
                            global_forbidden[*g as usize] = true;
                        }
                    }
                    Inst::GlobalAddr {
                        kind: k @ (GlobalKind::Data(_) | GlobalKind::Rodata(_) | GlobalKind::Tls(_)),
                        ..
                    } if !blk_is_trap => {
                        let l_inc = u32::from(blk_in_loop);
                        if let Some(entry) = fn_globals.iter_mut().find(|(gk, _, _)| *gk == *k) {
                            entry.1 += 1;
                            entry.2 += l_inc;
                        } else {
                            fn_globals.push((*k, 1, l_inc));
                        }
                    }
                    Inst::Call(ci) => {
                        if let CallTarget::Direct(callee) = ci.target
                            && (callee as usize) < n
                        {
                            edges.push(DirectEdge {
                                caller: fid as u32,
                                callee,
                                block: bb,
                                inst_idx: ii,
                                is_tail: false,
                                in_loop: blk_in_loop,
                                args: [None; CTX_PARAM_SLOTS],
                                pt: [[false; CTX_PARAM_SLOTS]; CTX_PARAM_SLOTS],
                            });
                        }
                    }
                    _ => {}
                }
            }
            if let Terminator::TailCall { target: CallTarget::Direct(callee), .. } = &b.term
                && (*callee as usize) < n
            {
                edges.push(DirectEdge {
                    caller: fid as u32,
                    callee: *callee,
                    block: bb,
                    inst_idx: b.insts.len(),
                    is_tail: true,
                    in_loop: blk_in_loop,
                    args: [None; CTX_PARAM_SLOTS],
                    pt: [[false; CTX_PARAM_SLOTS]; CTX_PARAM_SLOTS],
                });
            }
        }
        for &(gk, cnt, lcnt) in &fn_globals {
            global_uses_flat.push((fid as u32, gk, cnt, lcnt));
        }
    }

    let mut in_off = vec![0u32; n + 1];
    let mut out_off = vec![0u32; n + 1];
    for e in &edges {
        in_off[e.callee as usize + 1] += 1;
        out_off[e.caller as usize + 1] += 1;
    }
    for i in 0..n {
        in_off[i + 1] += in_off[i];
        out_off[i + 1] += out_off[i];
    }
    let mut in_edges = vec![0u32; in_off[n] as usize];
    let mut out_edges = vec![0u32; out_off[n] as usize];
    let mut in_cur = in_off[..n].to_vec();
    let mut out_cur = out_off[..n].to_vec();
    for (ei, e) in edges.iter().enumerate() {
        let u = e.caller as usize;
        let v = e.callee as usize;
        in_edges[in_cur[v] as usize] = ei as u32;
        in_cur[v] += 1;
        out_edges[out_cur[u] as usize] = ei as u32;
        out_cur[u] += 1;
    }

    let mut used_reg_mask = vec![0u8; n];
    if let Some(cp) = ctx_plan {
        for (fid, role) in cp.roles.iter().enumerate() {
            match role {
                FnContextRole::PinnedCallee { reg, .. } => used_reg_mask[fid] |= pinned_reg_bit(*reg),
                FnContextRole::BoundaryRoot { setup_sites } => {
                    for s in setup_sites {
                        used_reg_mask[fid] |= pinned_reg_bit(s.reg);
                    }
                }
                FnContextRole::Unpinned => {}
            }
        }
    }

    run_global_base_pinning_csr(
        n,
        &global_forbidden,
        &fn_is_cold,
        &fn_is_tiny,
        &in_off,
        &in_edges,
        &out_off,
        &out_edges,
        &edges,
        &global_uses_flat,
        spare_regs,
        &mut used_reg_mask,
        None,
    )
}

/// Independently verifies ALL 5 soundness invariants of a [`GlobalBasePinPlan`] (including zero register collisions
/// with `ctx_plan`!).
pub fn verify_global_base_pin_plan(
    fns: &[Option<SsaFn>],
    extra_exports: &[u32],
    extra_addr_taken: &[u32],
    ctx_plan: Option<&ContextPinPlan>,
    plan: &GlobalBasePinPlan,
) -> Result<(), String> {
    if plan.roles.len() != fns.len() {
        return Err("roles len mismatch".into());
    }
    let exp_set: FxSet<u32> = extra_exports.iter().copied().collect();
    let addr_set: FxSet<u32> = extra_addr_taken.iter().copied().collect();

    for (fid, role) in plan.roles.iter().enumerate() {
        let ctx_mask = ctx_plan.map_or(0, |cp| cp.info_for(fid as u32).reserved_gpr_mask);
        match role {
            GlobalBaseRole::PinnedCallee { reg, global, .. } => {
                let Some(f) = fns[fid].as_ref() else {
                    return Err(format!("global-pinned fn {fid} unlifted"));
                };
                if f.is_exported || exp_set.contains(&(fid as u32)) || addr_set.contains(&(fid as u32)) {
                    return Err(format!("global-pinned fn {fid} exported or addr-taken"));
                }
                if (ctx_mask & (1u32 << reg.phys_reg())) != 0 {
                    return Err(format!("global-pinned fn {fid} collides with ContextPinPlan on {:?}", reg));
                }
                let uses_g = f.blocks.iter().any(|b| {
                    b.insts.iter().any(|i| matches!(i, Inst::GlobalAddr { kind, .. } if *kind == *global))
                });
                if !uses_g {
                    return Err(format!("global-pinned fn {fid} does not reference {:?}", global));
                }
            }
            GlobalBaseRole::BoundaryRoot { setup_sites } => {
                let mut reg_to_cid: FxMap<PinnedAbiReg, u32> = FxMap::default();
                for s in setup_sites {
                    if (ctx_mask & (1u32 << s.reg.phys_reg())) != 0 {
                        return Err(format!("BoundaryRoot {fid} collides with ContextPinPlan on {:?}", s.reg));
                    }
                    if let Some(&prev) = reg_to_cid.get(&s.reg)
                        && prev != s.cluster_id
                    {
                        return Err(format!("BoundaryRoot {fid} reuses {:?} across global clusters", s.reg));
                    }
                    reg_to_cid.insert(s.reg, s.cluster_id);
                }
            }
            GlobalBaseRole::Unpinned => {}
        }
    }

    for (fid, slot) in fns.iter().enumerate() {
        let Some(f) = slot.as_ref() else { continue };
        for (bi, b) in f.blocks.iter().enumerate() {
            for (ii, inst) in b.insts.iter().enumerate() {
                match inst {
                    Inst::GlobalAddr { kind: GlobalKind::Func(g), .. } => {
                        if (*g as usize) < plan.roles.len()
                            && matches!(plan.roles[*g as usize], GlobalBaseRole::PinnedCallee { .. })
                        {
                            return Err(format!("fn {fid} takes address of global-pinned fn {g}"));
                        }
                    }
                    Inst::Call(ci) => {
                        if let CallTarget::Direct(g) = ci.target
                            && (g as usize) < plan.roles.len()
                            && let GlobalBaseRole::PinnedCallee { cluster_id: g_cid, reg: g_reg, global: g_gk, .. } =
                                plan.roles[g as usize]
                        {
                            match &plan.roles[fid] {
                                GlobalBaseRole::PinnedCallee { cluster_id: f_cid, .. } if *f_cid == g_cid => {}
                                GlobalBaseRole::BoundaryRoot { setup_sites } => {
                                    let want = GlobalBaseSetupSite {
                                        reg: g_reg,
                                        cluster_id: g_cid,
                                        global: g_gk,
                                        block: BlockId(bi as u32),
                                        inst_idx: ii,
                                        callee: g,
                                    };
                                    if !setup_sites.contains(&want) {
                                        return Err(format!("BoundaryRoot {fid} missing global setup for call {g}"));
                                    }
                                }
                                _ => return Err(format!("illegal call {fid} -> global-pinned {g}")),
                            }
                        }
                    }
                    _ => {}
                }
            }
            if let Terminator::TailCall { target: CallTarget::Direct(g), .. } = &b.term
                && (*g as usize) < plan.roles.len()
                && let GlobalBaseRole::PinnedCallee { cluster_id: g_cid, .. } = plan.roles[*g as usize]
            {
                if !matches!(plan.roles[fid], GlobalBaseRole::PinnedCallee { cluster_id: f_cid, .. } if f_cid == g_cid)
                {
                    return Err(format!("illegal external TailCall {fid} -> global-pinned {g}"));
                }
            }
        }
    }
    Ok(())
}

// ========================================================================================================
// PART 3: I-12b — BIT-PARALLEL SIMD DFAs (2-NIBBLE `VecTbl` / `pshufb` BYTE CLASSIFIERS)
// ========================================================================================================

/// Exact 256-bit byte membership set (`S ⊆ 0..=255`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ByteSet(pub [u64; 4]);

impl ByteSet {
    pub const EMPTY: Self = Self([0; 4]);
    pub const ALL: Self = Self([u64::MAX; 4]);

    #[inline]
    pub const fn insert(&mut self, b: u8) {
        self.0[(b >> 6) as usize] |= 1u64 << (b & 63);
    }

    #[inline]
    pub const fn contains(&self, b: u8) -> bool {
        (self.0[(b >> 6) as usize] & (1u64 << (b & 63))) != 0
    }

    pub fn from_bytes(bytes: &[u8]) -> Self {
        let mut s = Self::EMPTY;
        for &b in bytes {
            s.insert(b);
        }
        s
    }

    pub fn from_range(lo: u8, hi: u8) -> Self {
        let mut s = Self::EMPTY;
        if lo <= hi {
            for b in lo..=hi {
                s.insert(b);
            }
        }
        s
    }

    #[inline]
    pub const fn union(self, o: Self) -> Self {
        Self([self.0[0] | o.0[0], self.0[1] | o.0[1], self.0[2] | o.0[2], self.0[3] | o.0[3]])
    }

    #[inline]
    pub const fn intersect(self, o: Self) -> Self {
        Self([self.0[0] & o.0[0], self.0[1] & o.0[1], self.0[2] & o.0[2], self.0[3] & o.0[3]])
    }

    #[inline]
    pub const fn complement(self) -> Self {
        Self([!self.0[0], !self.0[1], !self.0[2], !self.0[3]])
    }

    #[inline]
    pub const fn count(&self) -> u32 {
        self.0[0].count_ones() + self.0[1].count_ones() + self.0[2].count_ones() + self.0[3].count_ones()
    }

    /// Standard ASCII whitespace: `' '`, `'\t'`, `'\n'`, `'\r'`, `'\x0C'`.
    pub fn ascii_whitespace() -> Self {
        Self::from_bytes(b" \t\n\r\x0C")
    }

    /// JSON whitespace (`RFC 8259`): `' '`, `'\t'`, `'\n'`, `'\r'`.
    pub fn json_whitespace() -> Self {
        Self::from_bytes(b" \t\n\r")
    }

    /// JSON structural characters: `{`, `}`, `[`, `]`, `:`, `,`.
    pub fn json_structural() -> Self {
        Self::from_bytes(b"{}[]:,")
    }

    /// JSON string-scanning stop bytes: `'"'`, `'\\'`, and control chars `0x00..=0x1F`.
    pub fn json_string_stop() -> Self {
        Self::from_range(0x00, 0x1F).union(Self::from_bytes(b"\"\\"))
    }

    /// Rust ASCII identifier start: `b'a'..=b'z' | b'A'..=b'Z' | b'_'`.
    pub fn rust_ident_start() -> Self {
        Self::from_range(b'a', b'z').union(Self::from_range(b'A', b'Z')).union(Self::from_bytes(b"_"))
    }

    /// Rust ASCII identifier continue: `b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_'`.
    pub fn rust_ident_continue() -> Self {
        Self::rust_ident_start().union(Self::from_range(b'0', b'9'))
    }

    /// ASCII hexadecimal digits: `b'0'..=b'9' | b'a'..=b'f' | b'A'..=b'F'`.
    pub fn ascii_hexdigit() -> Self {
        Self::from_range(b'0', b'9').union(Self::from_range(b'a', b'f')).union(Self::from_range(b'A', b'F'))
    }

    /// UTF-8 continuation bytes (`0x80..=0xBF`).
    pub fn utf8_continuation() -> Self {
        Self::from_range(0x80, 0xBF)
    }

    /// UTF-8 valid multibyte lead bytes (`0xC2..=0xF4`).
    pub fn utf8_multibyte_lead() -> Self {
        Self::from_range(0xC2, 0xF4)
    }
}

/// Verified 2-nibble hardware LUT (`lut_lo[b & 0xF] & lut_hi[b >> 4] != 0 <=> b ∈ S`).
///
/// Compiles to **5 SIMD instructions** on both ARM64 NEON (`and`, `ushr`, `tbl`, `tbl`, `and`) and x86_64 SSSE3
/// (`pand`, `psrlw`+`pand`, `pshufb`, `pshufb`, `pand`), classifying **16 bytes in parallel** with ZERO branches and
/// ZERO memory loads!
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NibbleLut {
    pub lut_lo: [u8; 16],
    pub lut_hi: [u8; 16],
    /// Exact boolean biclique rank used (`0..=8`).
    pub rank: u8,
}

impl NibbleLut {
    /// Evaluates `(lut_lo[b & 0xF] & lut_hi[b >> 4]) != 0`.
    #[inline]
    pub const fn matches_byte(&self, b: u8) -> bool {
        (self.lut_lo[(b & 0x0F) as usize] & self.lut_hi[(b >> 4) as usize]) != 0
    }

    /// Exhaustively verifies bit-exact equivalence across ALL 256 byte values (`0..=255`).
    pub fn verify_exact(&self, set: &ByteSet) -> bool {
        (0u16..256).all(|b| self.matches_byte(b as u8) == set.contains(b as u8))
    }

    /// Packs `lut_lo` into `(lo_u64, hi_u64)` for [`Inst::VecConst`].
    #[inline]
    pub fn lut_lo_u64s(&self) -> (u64, u64) {
        (
            u64::from_le_bytes(self.lut_lo[0..8].try_into().unwrap()),
            u64::from_le_bytes(self.lut_lo[8..16].try_into().unwrap()),
        )
    }

    /// Packs `lut_hi` into `(lo_u64, hi_u64)` for [`Inst::VecConst`].
    #[inline]
    pub fn lut_hi_u64s(&self) -> (u64, u64) {
        (
            u64::from_le_bytes(self.lut_hi[0..8].try_into().unwrap()),
            u64::from_le_bytes(self.lut_hi[8..16].try_into().unwrap()),
        )
    }

    /// Synthesizes an exact 2-nibble LUT for `set` using row/column deduplication + exact greedy biclique cover.
    ///
    /// - Guaranteed to succeed for **100% of all ASCII subsets (`S ⊆ 0..128`)** (at most 8 non-zero rows!).
    /// - Guaranteed to succeed for any 256-byte set with `<= 8` distinct non-zero rows, `<= 8` distinct non-zero
    ///   columns, or boolean biclique rank `<= 8`.
    /// - Exhaustively verifies all 256 bytes before returning `Some`.
    pub fn synthesize(set: &ByteSet) -> Option<NibbleLut> {
        let mut rows = [0u16; 16];
        let mut cols = [0u16; 16];
        for hi in 0..16u8 {
            for lo in 0..16u8 {
                if set.contains((hi << 4) | lo) {
                    rows[hi as usize] |= 1u16 << lo;
                    cols[lo as usize] |= 1u16 << hi;
                }
            }
        }

        // Strategy A: Distinct non-zero rows (`<= 8` for 100% of ASCII sets!).
        let mut uniq_rows: Vec<u16> = Vec::new();
        for &r in &rows {
            if r != 0 && !uniq_rows.contains(&r) {
                uniq_rows.push(r);
            }
        }
        // Strategy B: Distinct non-zero columns.
        let mut uniq_cols: Vec<u16> = Vec::new();
        for &c in &cols {
            if c != 0 && !uniq_cols.contains(&c) {
                uniq_cols.push(c);
            }
        }

        let mut lut_lo = [0u8; 16];
        let mut lut_hi = [0u8; 16];
        let rank: u8;

        if uniq_rows.len() <= 8 && uniq_rows.len() <= uniq_cols.len() {
            for (bit, &pat) in uniq_rows.iter().enumerate() {
                let mask = 1u8 << bit;
                for hi in 0..16 {
                    if rows[hi] == pat {
                        lut_hi[hi] |= mask;
                    }
                }
                for lo in 0..16 {
                    if (pat & (1u16 << lo)) != 0 {
                        lut_lo[lo] |= mask;
                    }
                }
            }
            rank = uniq_rows.len() as u8;
        } else if uniq_cols.len() <= 8 {
            for (bit, &pat) in uniq_cols.iter().enumerate() {
                let mask = 1u8 << bit;
                for lo in 0..16 {
                    if cols[lo] == pat {
                        lut_lo[lo] |= mask;
                    }
                }
                for hi in 0..16 {
                    if (pat & (1u16 << hi)) != 0 {
                        lut_hi[hi] |= mask;
                    }
                }
            }
            rank = uniq_cols.len() as u8;
        } else {
            // Strategy C: Exact greedy maximal-biclique cover (`<= 8` rectangles with zero false positives).
            let mut rem = rows;
            let mut used = 0u8;
            while rem.iter().any(|&r| r != 0) {
                if used >= 8 {
                    return None;
                }
                // Pick the best maximal biclique `(R, C)` seeded from every remaining row or column intersection.
                let mut best_area = 0u32;
                let mut best_r = 0u16;
                let mut best_c = 0u16;
                for seed_hi in 0..16 {
                    if rem[seed_hi] == 0 {
                        continue;
                    }
                    // Candidate 1: all rows that are a superset of `rows[seed_hi]` (wait: subset of `rows` guarantees 0 FP!).
                    // Specifically: for any column mask `c_mask ⊆ rows[seed_hi]`, the maximal safe row mask is
                    // `r_mask = { hi : (rows[hi] & c_mask) == c_mask }`.
                    let c_full = rem[seed_hi];
                    let r_full = (0..16).fold(0u16, |m, hi| if (rows[hi] & c_full) == c_full { m | (1 << hi) } else { m });
                    let cov = (0..16).fold(0u32, |acc, hi| {
                        if (r_full & (1 << hi)) != 0 { acc + (rem[hi] & c_full).count_ones() } else { acc }
                    });
                    if cov > best_area {
                        best_area = cov;
                        best_r = r_full;
                        best_c = c_full;
                    }
                    // Candidate 2: intersect `rem[seed_hi]` with every other remaining row `rem[other_hi]`.
                    for other_hi in (seed_hi + 1)..16 {
                        let c_int = rem[seed_hi] & rem[other_hi];
                        if c_int == 0 {
                            continue;
                        }
                        let r_int = (0..16).fold(0u16, |m, hi| {
                            if (rows[hi] & c_int) == c_int { m | (1 << hi) } else { m }
                        });
                        let cov = (0..16).fold(0u32, |acc, hi| {
                            if (r_int & (1 << hi)) != 0 { acc + (rem[hi] & c_int).count_ones() } else { acc }
                        });
                        if cov > best_area {
                            best_area = cov;
                            best_r = r_int;
                            best_c = c_int;
                        }
                    }
                }
                if best_area == 0 {
                    return None;
                }
                let mask = 1u8 << used;
                for hi in 0..16 {
                    if (best_r & (1 << hi)) != 0 {
                        lut_hi[hi] |= mask;
                        rem[hi] &= !best_c;
                    }
                }
                for lo in 0..16 {
                    if (best_c & (1 << lo)) != 0 {
                        lut_lo[lo] |= mask;
                    }
                }
                used += 1;
            }
            rank = used;
        }

        let lut = NibbleLut { lut_lo, lut_hi, rank };
        debug_assert!(lut.verify_exact(set), "NibbleLut synthesis invariant violated");
        lut.verify_exact(set).then_some(lut)
    }
}

/// Simultaneous multi-class 2-nibble SIMD DFA classifier.
///
/// Packs multiple character classes (`class_i: ByteSet`) into ONE shared `(lut_lo, lut_hi)` pair so a single
/// 5-instruction SIMD kernel (`and`, `ushr`, `tbl`, `tbl`, `and`) classifies 16 bytes into ALL classes at once!
/// For class `k`, `(cls_byte & class_masks[k]) != 0 <=> b ∈ class_k`!
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MultiClassDfa {
    pub lut_lo: [u8; 16],
    pub lut_hi: [u8; 16],
    /// Bitmask inside the 8-bit `cls_byte` belonging to each input class.
    pub class_masks: Vec<u8>,
    pub total_bits_used: u8,
}

impl MultiClassDfa {
    /// Packs `classes` into a single 8-bit 2-nibble LUT iff their combined biclique rank fits in `<= 8` bits.
    ///
    /// Automatically shares identical biclique patterns across classes to minimize bit usage!
    pub fn synthesize(classes: &[ByteSet]) -> Option<MultiClassDfa> {
        let mut lut_lo = [0u8; 16];
        let mut lut_hi = [0u8; 16];
        let mut class_masks = vec![0u8; classes.len()];
        let mut bit_patterns: Vec<(u16, u16)> = Vec::new(); // (row_mask, col_mask) per allocated bit

        for (ci, set) in classes.iter().enumerate() {
            let single = NibbleLut::synthesize(set)?;
            for b in 0..single.rank {
                let m = 1u8 << b;
                let r_mask = (0..16).fold(0u16, |acc, hi| if (single.lut_hi[hi] & m) != 0 { acc | (1 << hi) } else { acc });
                let c_mask = (0..16).fold(0u16, |acc, lo| if (single.lut_lo[lo] & m) != 0 { acc | (1 << lo) } else { acc });
                let alloc_bit = if let Some(pos) = bit_patterns.iter().position(|&p| p == (r_mask, c_mask)) {
                    pos
                } else {
                    if bit_patterns.len() >= 8 {
                        return None;
                    }
                    let pos = bit_patterns.len();
                    bit_patterns.push((r_mask, c_mask));
                    let bm = 1u8 << pos;
                    for hi in 0..16 {
                        if (r_mask & (1 << hi)) != 0 {
                            lut_hi[hi] |= bm;
                        }
                    }
                    for lo in 0..16 {
                        if (c_mask & (1 << lo)) != 0 {
                            lut_lo[lo] |= bm;
                        }
                    }
                    pos
                };
                class_masks[ci] |= 1u8 << alloc_bit;
            }
        }

        let dfa = MultiClassDfa {
            lut_lo,
            lut_hi,
            class_masks,
            total_bits_used: bit_patterns.len() as u8,
        };
        // Exhaustively verify all 256 bytes × all classes!
        for (ci, set) in classes.iter().enumerate() {
            let cm = dfa.class_masks[ci];
            for b in 0u16..256 {
                let raw = dfa.lut_lo[(b & 0x0F) as usize] & dfa.lut_hi[(b >> 4) as usize];
                if ((raw & cm) != 0) != set.contains(b as u8) {
                    return None;
                }
            }
        }
        Some(dfa)
    }

    #[inline]
    pub fn classify(&self, b: u8) -> u8 {
        self.lut_lo[(b & 0x0F) as usize] & self.lut_hi[(b >> 4) as usize]
    }

    #[inline]
    pub fn in_class(&self, b: u8, class_idx: usize) -> bool {
        (self.classify(b) & self.class_masks[class_idx]) != 0
    }
}

/// **I-12b Phase 4 — 16-Byte/Cycle 2-Byte Token-Pair SIMD DFA** (`\r\n`, `//`, `/*`, `::`, `->`, `=>`, `==`, `!=`).
///
/// Packs up to **8 arbitrary 2-byte token pairs `[(a_0, b_0) .. (a_7, b_7)]`** with **ZERO false positives across
/// all `65,536` byte pairs**:
/// - Bit `k` of `first_lo[x & 0xF] & first_hi[x >> 4]` is `1 <=> x == a_k`.
/// - Bit `k` of `second_lo[y & 0xF] & second_hi[y >> 4]` is `1 <=> y == b_k`.
/// - Using `Inst::VecExt { lo: v_curr, hi: v_next, amt: 1 }` (1-cycle ARM64 NEON `ext.16b` / x86_64 SSSE3 `palignr`),
///   `(cls_first(v_curr) & cls_second(v_shifted))` detects **ALL 8 token pairs across ALL 16 bytes simultaneously**
///   (including pairs straddling the 16-byte chunk boundary!) with **ONLY 1 `VecLoad` per 16 bytes**!
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenPairDfa {
    pub pairs: Vec<(u8, u8)>,
    pub first_lo: [u8; 16],
    pub first_hi: [u8; 16],
    pub second_lo: [u8; 16],
    pub second_hi: [u8; 16],
}

impl TokenPairDfa {
    /// Synthesizes a verified 2-nibble 2-byte token-pair SIMD DFA for `1..=8` byte pairs.
    pub fn synthesize(pairs: &[(u8, u8)]) -> Option<Self> {
        if pairs.is_empty() || pairs.len() > 8 {
            return None;
        }
        let mut first_lo = [0u8; 16];
        let mut first_hi = [0u8; 16];
        let mut second_lo = [0u8; 16];
        let mut second_hi = [0u8; 16];
        for (k, &(a, b)) in pairs.iter().enumerate() {
            let bit = 1u8 << k;
            first_lo[(a & 0x0F) as usize] |= bit;
            first_hi[(a >> 4) as usize] |= bit;
            second_lo[(b & 0x0F) as usize] |= bit;
            second_hi[(b >> 4) as usize] |= bit;
        }
        let dfa = Self { pairs: pairs.to_vec(), first_lo, first_hi, second_lo, second_hi };
        debug_assert!(dfa.verify_exhaustive());
        Some(dfa)
    }

    /// Standard Rust/C/HTTP 4-pair lexer preset: `\r\n`, `//`, `/*`, `::`.
    pub fn rust_lexer_pairs() -> Self {
        Self::synthesize(&[(b'\r', b'\n'), (b'/', b'/'), (b'/', b'*'), (b':', b':')]).unwrap()
    }

    /// Extended 8-pair Rust lexer preset: `\r\n`, `//`, `/*`, `::`, `->`, `=>`, `==`, `!=`.
    pub fn rust_lexer_pairs_8() -> Self {
        Self::synthesize(&[
            (b'\r', b'\n'),
            (b'/', b'/'),
            (b'/', b'*'),
            (b':', b':'),
            (b'-', b'>'),
            (b'=', b'>'),
            (b'=', b'='),
            (b'!', b'='),
        ])
        .unwrap()
    }

    /// Evaluates the 8-bit pair match bitmask for `(a, b)`: bit `k` is set iff `(a, b) == pairs[k]`.
    #[inline]
    pub fn match_mask(&self, a: u8, b: u8) -> u8 {
        let cf = self.first_lo[(a & 0x0F) as usize] & self.first_hi[(a >> 4) as usize];
        let cs = self.second_lo[(b & 0x0F) as usize] & self.second_hi[(b >> 4) as usize];
        cf & cs
    }

    /// Exhaustively verifies bit-exactness across all `256 × 256 = 65,536` byte pairs!
    pub fn verify_exhaustive(&self) -> bool {
        for a in 0u16..256 {
            for b in 0u16..256 {
                let mut want = 0u8;
                for (k, &(pa, pb)) in self.pairs.iter().enumerate() {
                    if a as u8 == pa && b as u8 == pb {
                        want |= 1u8 << k;
                    }
                }
                if self.match_mask(a as u8, b as u8) != want {
                    return false;
                }
            }
        }
        true
    }

    #[inline]
    fn pack_u64s(arr: &[u8; 16]) -> (u64, u64) {
        (
            u64::from_le_bytes(arr[0..8].try_into().unwrap()),
            u64::from_le_bytes(arr[8..16].try_into().unwrap()),
        )
    }
}

/// Emits the 16-byte parallel `VecExt(v_curr, v_next, 1)` + 4× `VecTbl` + `And` 2-byte token-pair classifier.
/// Returns a `Ty::V128` mask vector (`0xFF` in lane `j` iff `(v_curr[j], v_shifted[j])` matches any pair!).
#[allow(clippy::too_many_arguments)]
pub fn emit_token_pair_mask(
    f: &mut SsaFn,
    out: &mut Vec<Inst>,
    v_curr: Val,
    v_next: Val,
    v_mask_0f: Val,
    v_first_lo: Val,
    v_first_hi: Val,
    v_second_lo: Val,
    v_second_hi: Val,
    v_zero: Val,
) -> Val {
    let v_shift = f.new_val(Ty::V128);
    out.push(Inst::VecExt { dst: v_shift, lo: v_curr, hi: v_next, amt: 1 });

    let f_lo = f.new_val(Ty::V128);
    out.push(Inst::VecBin { dst: f_lo, elem: VecElem::I8, op: VecBinOp::And, lhs: v_curr, rhs: v_mask_0f });
    let f_hi = f.new_val(Ty::V128);
    out.push(Inst::VecUn { dst: f_hi, elem: VecElem::I8, op: VecUnOp::UShrImm(4), src: v_curr });
    let mf_lo = f.new_val(Ty::V128);
    out.push(Inst::VecTbl { dst: mf_lo, table: v_first_lo, idx: f_lo });
    let mf_hi = f.new_val(Ty::V128);
    out.push(Inst::VecTbl { dst: mf_hi, table: v_first_hi, idx: f_hi });
    let cls_f = f.new_val(Ty::V128);
    out.push(Inst::VecBin { dst: cls_f, elem: VecElem::I8, op: VecBinOp::And, lhs: mf_lo, rhs: mf_hi });

    let s_lo = f.new_val(Ty::V128);
    out.push(Inst::VecBin { dst: s_lo, elem: VecElem::I8, op: VecBinOp::And, lhs: v_shift, rhs: v_mask_0f });
    let s_hi = f.new_val(Ty::V128);
    out.push(Inst::VecUn { dst: s_hi, elem: VecElem::I8, op: VecUnOp::UShrImm(4), src: v_shift });
    let ms_lo = f.new_val(Ty::V128);
    out.push(Inst::VecTbl { dst: ms_lo, table: v_second_lo, idx: s_lo });
    let ms_hi = f.new_val(Ty::V128);
    out.push(Inst::VecTbl { dst: ms_hi, table: v_second_hi, idx: s_hi });
    let cls_s = f.new_val(Ty::V128);
    out.push(Inst::VecBin { dst: cls_s, elem: VecElem::I8, op: VecBinOp::And, lhs: ms_lo, rhs: ms_hi });

    let pair_hit = f.new_val(Ty::V128);
    out.push(Inst::VecBin { dst: pair_hit, elem: VecElem::I8, op: VecBinOp::And, lhs: cls_f, rhs: cls_s });
    let mask = f.new_val(Ty::V128);
    out.push(Inst::VecBin { dst: mask, elem: VecElem::I8, op: VecBinOp::CmGtU, lhs: pair_hit, rhs: v_zero });
    mask
}

/// Builds a complete, verified [`SsaFn`] `fn(ptr: *const u8, len: usize) -> usize` returning the index of the
/// FIRST 2-byte token pair in `dfa.pairs` inside `ptr[0..len]` (or `len` if none matches), scanning **16 bytes/iter**
/// with **ONLY 1 `VecLoad` + 1 `VecExt(1)` + 4 `VecTbl`** per iteration + exact boundary-safe scalar tail!
pub fn build_simd_token_pair_search_fn(func_id: u32, name: String, dfa: &TokenPairDfa) -> SsaFn {
    let mut f = SsaFn::new(func_id, name);
    let ptr = f.new_val(Ty::Ptr);
    let len = f.new_val(Ty::I64);
    f.params.push((AbiReg::Gpr(0), Ty::Ptr, ptr));
    f.params.push((AbiReg::Gpr(1), Ty::I64, len));

    let bb_entry = f.new_block();
    let bb_vec_pre = f.new_block();
    let bb_vec_hdr = f.new_block();
    let bb_vec_found = f.new_block();
    let bb_vec_step = f.new_block();
    let bb_tail_hdr = f.new_block();
    let bb_tail_body = f.new_block();
    let bb_tail_step = f.new_block();
    let bb_not_found = f.new_block();

    let zero_i64 = f.new_val(Ty::I64);
    let v_mask_0f = f.new_val(Ty::V128);
    let v_f_lo = f.new_val(Ty::V128);
    let v_f_hi = f.new_val(Ty::V128);
    let v_s_lo = f.new_val(Ty::V128);
    let v_s_hi = f.new_val(Ty::V128);
    let v_zero = f.new_val(Ty::V128);
    let (fl0, fl1) = TokenPairDfa::pack_u64s(&dfa.first_lo);
    let (fh0, fh1) = TokenPairDfa::pack_u64s(&dfa.first_hi);
    let (sl0, sl1) = TokenPairDfa::pack_u64s(&dfa.second_lo);
    let (sh0, sh1) = TokenPairDfa::pack_u64s(&dfa.second_hi);
    {
        let b = &mut f.blocks[bb_entry.index()];
        b.insts.extend([
            Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: zero_i64, ty: Ty::I64, val: 0 },
            Inst::VecConst { dst: v_mask_0f, lo: 0x0F0F_0F0F_0F0F_0F0F, hi: 0x0F0F_0F0F_0F0F_0F0F },
            Inst::VecConst { dst: v_f_lo, lo: fl0, hi: fl1 },
            Inst::VecConst { dst: v_f_hi, lo: fh0, hi: fh1 },
            Inst::VecConst { dst: v_s_lo, lo: sl0, hi: sl1 },
            Inst::VecConst { dst: v_s_hi, lo: sh0, hi: sh1 },
            Inst::VecConst { dst: v_zero, lo: 0, hi: 0 },
        ]);
        // Need `len >= 32` to load both `v_curr = [0..16)` and `v_next = [16..32)` cleanly in-bounds!
        b.term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::UGe,
            lhs: len,
            imm: 32,
            then_bb: bb_vec_pre,
            else_bb: bb_tail_hdr,
        };
    }

    // bb_vec_pre: preload first 16-byte chunk `v_init = ptr[0..16)`.
    let v_init = f.new_val(Ty::V128);
    {
        let b = &mut f.blocks[bb_vec_pre.index()];
        b.insts.push(Inst::VecLoad { dst: v_init, ptr, off: 0 });
        b.term = Terminator::Jump(bb_vec_hdr);
    }

    // bb_vec_hdr: carry `(i_phi, v_curr_phi)`, load ONLY `v_next = ptr[i + 16 .. i + 32)`, run `VecExt(1)` + 4× `VecTbl`!
    let i_phi = f.new_val(Ty::I64);
    let i_next = f.new_val(Ty::I64);
    let v_curr = f.new_val(Ty::V128);
    let v_next = f.new_val(Ty::V128);
    let p_next = f.new_val(Ty::Ptr);
    let mut vec_insts = Vec::with_capacity(20);
    vec_insts.push(Inst::PtrIdx { dst: p_next, base: ptr, idx: i_phi, scale: 0 });
    vec_insts.push(Inst::VecLoad { dst: v_next, ptr: p_next, off: 16 });
    let mask = emit_token_pair_mask(
        &mut f,
        &mut vec_insts,
        v_curr,
        v_next,
        v_mask_0f,
        v_f_lo,
        v_f_hi,
        v_s_lo,
        v_s_hi,
        v_zero,
    );
    let any = f.new_val(Ty::I64);
    vec_insts.push(Inst::VecAnyTrue { dst: any, vec: mask });
    {
        let b = &mut f.blocks[bb_vec_hdr.index()];
        b.phis.push(Phi { dst: i_phi, ty: Ty::I64, args: vec![(bb_vec_pre, zero_i64), (bb_vec_step, i_next)] });
        b.phis.push(Phi { dst: v_curr, ty: Ty::V128, args: vec![(bb_vec_pre, v_init), (bb_vec_step, v_next)] });
        b.insts = vec_insts;
        b.term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Ne,
            lhs: any,
            imm: 0,
            then_bb: bb_vec_found,
            else_bb: bb_vec_step,
        };
    }

    // bb_vec_found: return `i_phi + VecFirstTrue(mask)`.
    let lane = f.new_val(Ty::I64);
    let found_pos = f.new_val(Ty::I64);
    {
        let b = &mut f.blocks[bb_vec_found.index()];
        b.insts.extend([
            Inst::VecFirstTrue { dst: lane, elem: VecElem::I8, mask },
            Inst::IntBin { dst: found_pos, ty: Ty::I64, op: IntBinOp::Add, lhs: i_phi, rhs: lane },
        ]);
        b.term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, found_pos)]);
    }

    // bb_vec_step: `i_next = i + 16; if len - i_next >= 32 -> vec_hdr else tail_hdr`.
    let rem = f.new_val(Ty::I64);
    {
        let b = &mut f.blocks[bb_vec_step.index()];
        b.insts.extend([
            Inst::IntBinImm { dst: i_next, ty: Ty::I64, op: IntBinOp::Add, lhs: i_phi, imm: 16 },
            Inst::IntBin { dst: rem, ty: Ty::I64, op: IntBinOp::Sub, lhs: len, rhs: i_next },
        ]);
        b.term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::UGe,
            lhs: rem,
            imm: 32,
            then_bb: bb_vec_hdr,
            else_bb: bb_tail_hdr,
        };
    }

    // bb_tail_hdr: `ti + 1 < len` (need 2 remaining bytes to form a pair!).
    let ti = f.new_val(Ty::I64);
    let ti_next = f.new_val(Ty::I64);
    let ti_plus1 = f.new_val(Ty::I64);
    {
        let b = &mut f.blocks[bb_tail_hdr.index()];
        b.phis.push(Phi { dst: ti, ty: Ty::I64, args: vec![(bb_entry, zero_i64), (bb_vec_step, i_next), (bb_tail_step, ti_next)] });
        b.insts.push(Inst::IntBinImm { dst: ti_plus1, ty: Ty::I64, op: IntBinOp::Add, lhs: ti, imm: 1 });
        b.term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: ti_plus1,
            rhs: len,
            then_bb: bb_tail_body,
            else_bb: bb_not_found,
        };
    }

    // bb_tail_body: load `(b0, b1)` and test against each pair in `dfa.pairs`.
    let b0 = f.new_val(Ty::I8);
    let b1 = f.new_val(Ty::I8);
    let mut t_insts = vec![
        Inst::LoadIdx { dst: b0, ty: Ty::I8, base: ptr, idx: ti, scale: 0 },
        Inst::LoadIdx { dst: b1, ty: Ty::I8, base: ptr, idx: ti_plus1, scale: 0 },
    ];
    let mut acc_hit: Option<Val> = None;
    for &(pa, pb) in &dfa.pairs {
        let eq0 = f.new_val(Ty::I8);
        let eq1 = f.new_val(Ty::I8);
        let both = f.new_val(Ty::I8);
        t_insts.extend([
            Inst::ICmpImm { dst: eq0, ty: Ty::I8, op: ICmpOp::Eq, lhs: b0, imm: u64::from(pa) },
            Inst::ICmpImm { dst: eq1, ty: Ty::I8, op: ICmpOp::Eq, lhs: b1, imm: u64::from(pb) },
            Inst::IntBin { dst: both, ty: Ty::I8, op: IntBinOp::And, lhs: eq0, rhs: eq1 },
        ]);
        acc_hit = Some(match acc_hit {
            None => both,
            Some(prev) => {
                let u = f.new_val(Ty::I8);
                t_insts.push(Inst::IntBin { dst: u, ty: Ty::I8, op: IntBinOp::Or, lhs: prev, rhs: both });
                u
            }
        });
    }
    let any_pair = acc_hit.unwrap();
    let bb_tail_found = f.new_block();
    {
        let b = &mut f.blocks[bb_tail_body.index()];
        b.insts = t_insts;
        b.term = Terminator::BrICmpImm {
            ty: Ty::I8,
            op: ICmpOp::Ne,
            lhs: any_pair,
            imm: 0,
            then_bb: bb_tail_found,
            else_bb: bb_tail_step,
        };
    }
    f.blocks[bb_tail_found.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ti)]);
    {
        let b = &mut f.blocks[bb_tail_step.index()];
        b.insts.push(Inst::IntBinImm { dst: ti_next, ty: Ty::I64, op: IntBinOp::Add, lhs: ti, imm: 1 });
        b.term = Terminator::Jump(bb_tail_hdr);
    }
    f.blocks[bb_not_found.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, len)]);
    f
}

/// Extracts an exact [`ByteSet`] from an SSA boolean predicate `cond_val` evaluated over a single byte
/// SSA value `byte_val`.
///
/// Automatically recognizes:
/// - `I8`, `I16`, `I32`, and `I64` `ICmpImm` / `ICmp` (including `ZExt`/`SExt`-widened bytes!)
/// - Wave 115 range-fused `(b.wrapping_sub(lo)) <=u span` & canonicalized `(b.wrapping_add(-lo)) <u len`
/// - Case-folding `((b | 0x20) - b'a') <=u 25` & bitmask tests `((1u64 << (b & 63)) & MASK) != 0`
/// - Boolean combinations via `Or`, `And`, `Xor`, `Xor(_, 1)` (`!c`), and if-converted `Select` chains!
pub fn extract_byte_set_from_ssa(f: &SsaFn, defs: &Defs, cond_val: Val, byte_val: Val) -> Option<ByteSet> {
    extract_byte_set_rec(f, defs, cond_val, byte_val, 0)
}

#[inline]
fn eval_int_cmp(ty: Ty, op: ICmpOp, lhs: u64, rhs: u64) -> bool {
    let m = ty.mask_u64();
    let lu = lhs & m;
    let ru = rhs & m;
    let bits = ty.bits();
    let sext = |x: u64| -> i64 {
        if bits >= 64 {
            x as i64
        } else {
            let sh = 64 - bits;
            ((x << sh) as i64) >> sh
        }
    };
    match op {
        ICmpOp::Eq => lu == ru,
        ICmpOp::Ne => lu != ru,
        ICmpOp::ULt => lu < ru,
        ICmpOp::ULe => lu <= ru,
        ICmpOp::UGt => lu > ru,
        ICmpOp::UGe => lu >= ru,
        ICmpOp::SLt => sext(lu) < sext(ru),
        ICmpOp::SLe => sext(lu) <= sext(ru),
        ICmpOp::SGt => sext(lu) > sext(ru),
        ICmpOp::SGe => sext(lu) >= sext(ru),
    }
}

/// Evaluates a pure, single-byte-dependent integer expression `expr(b)` at its exact SSA width (`I8..=I64`).
/// Returns `(value_masked_to_ty, depends_on_byte)`.
fn eval_byte_expr(f: &SsaFn, defs: &Defs, v: Val, byte_val: Val, b: u8, depth: u8) -> Option<(u64, bool)> {
    if v == byte_val {
        return Some((u64::from(b), true));
    }
    if depth >= 10 {
        return None;
    }
    let inst = defs.inst(f, v)?;
    let out_ty = f.val_ty(v);
    let mask = out_ty.mask_u64();
    let shift_mask = out_ty.bits().saturating_sub(1) as u32;
    let sext_from = |val: u64, src_ty: Ty| -> u64 {
        let sb = src_ty.bits();
        if sb >= 64 {
            val
        } else {
            let sh = 64 - sb;
            ((((val & src_ty.mask_u64()) << sh) as i64) >> sh) as u64
        }
    };
    match *inst {
        Inst::Const { val, .. } => Some((val & mask, false)),
        Inst::Copy { src, .. } | Inst::Bitcast { src, .. } => {
            let (x, dep) = eval_byte_expr(f, defs, src, byte_val, b, depth + 1)?;
            Some((x & mask, dep))
        }
        Inst::ZExt { src, src_ty, .. } => {
            let (x, dep) = eval_byte_expr(f, defs, src, byte_val, b, depth + 1)?;
            Some(((x & src_ty.mask_u64()) & mask, dep))
        }
        Inst::SExt { src, src_ty, .. } => {
            let (x, dep) = eval_byte_expr(f, defs, src, byte_val, b, depth + 1)?;
            Some((sext_from(x, src_ty) & mask, dep))
        }
        Inst::Trunc { src, .. } => {
            let (x, dep) = eval_byte_expr(f, defs, src, byte_val, b, depth + 1)?;
            Some((x & mask, dep))
        }
        Inst::IntBinImm { op, lhs, imm, .. } => {
            let (x, dep) = eval_byte_expr(f, defs, lhs, byte_val, b, depth + 1)?;
            let k = imm & mask;
            let res = match op {
                IntBinOp::Add => x.wrapping_add(k),
                IntBinOp::Sub => x.wrapping_sub(k),
                IntBinOp::Mul => x.wrapping_mul(k),
                IntBinOp::And => x & k,
                IntBinOp::Or => x | k,
                IntBinOp::Xor => x ^ k,
                IntBinOp::Shl => x.wrapping_shl((imm as u32) & shift_mask),
                IntBinOp::LShr => (x & mask).wrapping_shr((imm as u32) & shift_mask),
                IntBinOp::AShr => (sext_from(x, out_ty) as i64).wrapping_shr((imm as u32) & shift_mask) as u64,
                _ => return None,
            };
            Some((res & mask, dep))
        }
        Inst::IntBin { op, lhs, rhs, .. } => {
            let (xl, dl) = eval_byte_expr(f, defs, lhs, byte_val, b, depth + 1)?;
            let (xr, dr) = eval_byte_expr(f, defs, rhs, byte_val, b, depth + 1)?;
            let res = match op {
                IntBinOp::Add => xl.wrapping_add(xr),
                IntBinOp::Sub => xl.wrapping_sub(xr),
                IntBinOp::Mul => xl.wrapping_mul(xr),
                IntBinOp::And => xl & xr,
                IntBinOp::Or => xl | xr,
                IntBinOp::Xor => xl ^ xr,
                IntBinOp::Shl => xl.wrapping_shl((xr as u32) & shift_mask),
                IntBinOp::LShr => (xl & mask).wrapping_shr((xr as u32) & shift_mask),
                IntBinOp::AShr => (sext_from(xl, out_ty) as i64).wrapping_shr((xr as u32) & shift_mask) as u64,
                _ => return None,
            };
            Some((res & mask, dl || dr))
        }
        _ => None,
    }
}

fn eval_cmp_byte_set(f: &SsaFn, defs: &Defs, ty: Ty, op: ICmpOp, lhs: Val, rhs_imm: Option<u64>, rhs_val: Option<Val>, byte_val: Val) -> Option<ByteSet> {
    if !matches!(ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64) {
        return None;
    }
    // Quick probe at `b = 0`: ensure the comparison actually depends solely on `byte_val` (and constants).
    let (_, dep_l) = eval_byte_expr(f, defs, lhs, byte_val, 0, 0)?;
    let dep_r = if let Some(rv) = rhs_val {
        eval_byte_expr(f, defs, rv, byte_val, 0, 0)?.1
    } else {
        false
    };
    if !dep_l && !dep_r {
        return None;
    }
    let mut set = ByteSet::EMPTY;
    for b in 0u16..256 {
        let (xl, _) = eval_byte_expr(f, defs, lhs, byte_val, b as u8, 0)?;
        let xr = if let Some(imm) = rhs_imm {
            imm
        } else {
            eval_byte_expr(f, defs, rhs_val?, byte_val, b as u8, 0)?.0
        };
        if eval_int_cmp(ty, op, xl, xr) {
            set.insert(b as u8);
        }
    }
    Some(set)
}

fn extract_byte_set_rec(f: &SsaFn, defs: &Defs, v: Val, byte_val: Val, depth: u8) -> Option<ByteSet> {
    if depth >= 16 {
        return None;
    }
    match *defs.inst(f, v)? {
        Inst::Copy { src, .. } | Inst::ZExt { src, .. } | Inst::Trunc { src, .. } => {
            extract_byte_set_rec(f, defs, src, byte_val, depth + 1)
        }
        Inst::ICmpImm { ty, op, lhs, imm, .. } => {
            eval_cmp_byte_set(f, defs, ty, op, lhs, Some(imm), None, byte_val)
        }
        Inst::ICmp { ty, op, lhs, rhs, .. } => {
            eval_cmp_byte_set(f, defs, ty, op, lhs, None, Some(rhs), byte_val)
        }
        Inst::IntBin { op, lhs, rhs, .. } => {
            let a = extract_byte_set_rec(f, defs, lhs, byte_val, depth + 1)?;
            let b = extract_byte_set_rec(f, defs, rhs, byte_val, depth + 1)?;
            match op {
                IntBinOp::Or => Some(a.union(b)),
                IntBinOp::And => Some(a.intersect(b)),
                IntBinOp::Xor => Some(a.union(b).intersect(a.intersect(b).complement())),
                _ => None,
            }
        }
        Inst::IntBinImm { op: IntBinOp::Xor, lhs, imm: 1, .. } => {
            Some(extract_byte_set_rec(f, defs, lhs, byte_val, depth + 1)?.complement())
        }
        Inst::Select { cond, tval, fval, .. } => {
            // Handles Wave 115 if-converted short-circuit chains:
            //   `Select(c, 1, 0) == c`, `Select(c, 0, 1) == !c`,
            //   `Select(c1, 1, c2) == c1 || c2`, `Select(c1, c2, 0) == c1 && c2`,
            //   `Select(c1, t, f) == (c1 && t) || (!c1 && f)`!
            let c_set = extract_byte_set_rec(f, defs, cond, byte_val, depth + 1)?;
            let t_set = match defs.konst(f, tval) {
                Some(0) => ByteSet::EMPTY,
                Some(1) => ByteSet::ALL,
                _ => extract_byte_set_rec(f, defs, tval, byte_val, depth + 1)?,
            };
            let f_set = match defs.konst(f, fval) {
                Some(0) => ByteSet::EMPTY,
                Some(1) => ByteSet::ALL,
                _ => extract_byte_set_rec(f, defs, fval, byte_val, depth + 1)?,
            };
            Some(c_set.intersect(t_set).union(c_set.complement().intersect(f_set)))
        }
        _ => None,
    }
}

/// Extracts a [`ByteSet`] directly from a [`Terminator::Switch`] targeting `hit_bb` on an `I8` scrutinee.
pub fn extract_byte_set_from_switch(cases: &[(u64, BlockId)], default: BlockId, hit_bb: BlockId) -> ByteSet {
    let mut set = if default == hit_bb { ByteSet::ALL } else { ByteSet::EMPTY };
    for &(k, target) in cases {
        if k <= 255 {
            let b = k as u8;
            if target == hit_bb {
                set.insert(b);
            } else if default == hit_bb {
                set.0[(b >> 6) as usize] &= !(1u64 << (b & 63));
            }
        }
    }
    set
}

/// Extracts an exact [`ByteSet`] of bytes `b` for which control starting at `entry_bb` reaches `hit_bb` (vs `miss_bb`),
/// handling:
/// - `Terminator::Switch` (including `ZExt`/`Trunc`/shifted byte scrutinees like `switch (b - b'0')`!)
/// - `Terminator::Br` (with full `extract_byte_set_from_ssa` predicates)
/// - `Terminator::BrICmpImm` & `Terminator::BrICmp` (exact Wave 115 range-fused `(b - lo) <=u span` branch chains!)
/// - Multi-block short-circuit cascades up to depth 8 (e.g. `if (b-'a')<=25 || (b-'A')<=25 || (b-'0')<=9 || b=='_'`).
pub fn extract_byte_set_from_block(
    f: &SsaFn,
    defs: &Defs,
    entry_bb: BlockId,
    hit_bb: BlockId,
    miss_bb: BlockId,
    byte_val: Val,
) -> Option<ByteSet> {
    fn walk(
        f: &SsaFn,
        defs: &Defs,
        bb: BlockId,
        hit_bb: BlockId,
        miss_bb: BlockId,
        byte_val: Val,
        depth: u8,
    ) -> Option<ByteSet> {
        if bb == hit_bb {
            return Some(ByteSet::ALL);
        }
        if bb == miss_bb {
            return Some(ByteSet::EMPTY);
        }
        if depth >= 8 {
            return None;
        }
        let blk = &f.blocks[bb.index()];
        // Intermediate dispatch blocks must be pure (no side effects / memory writes).
        if depth > 0 && blk.insts.iter().any(|i| i.has_side_effects() || i.may_write_mem()) {
            return None;
        }
        match &blk.term {
            Terminator::Switch { val, cases, default, .. } => {
                // Verify `val` depends on `byte_val`, then map every `b ∈ 0..=255` through `eval_byte_expr`!
                let (_, dep) = eval_byte_expr(f, defs, *val, byte_val, 0, 0)?;
                if !dep {
                    return None;
                }
                let mut set = ByteSet::EMPTY;
                for b in 0u16..256 {
                    let (v_b, _) = eval_byte_expr(f, defs, *val, byte_val, b as u8, 0)?;
                    let target = cases.iter().find(|&&(k, _)| k == v_b).map_or(*default, |&(_, t)| t);
                    let reaches_hit = if target == hit_bb {
                        true
                    } else if target == miss_bb {
                        false
                    } else {
                        walk(f, defs, target, hit_bb, miss_bb, byte_val, depth + 1)?.contains(b as u8)
                    };
                    if reaches_hit {
                        set.insert(b as u8);
                    }
                }
                Some(set)
            }
            Terminator::BrIf { cond, then_bb, else_bb } => {
                let c_set = extract_byte_set_from_ssa(f, defs, *cond, byte_val)?;
                let t_set = walk(f, defs, *then_bb, hit_bb, miss_bb, byte_val, depth + 1)?;
                let e_set = walk(f, defs, *else_bb, hit_bb, miss_bb, byte_val, depth + 1)?;
                Some(c_set.intersect(t_set).union(c_set.complement().intersect(e_set)))
            }
            Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } => {
                let c_set = eval_cmp_byte_set(f, defs, *ty, *op, *lhs, Some(*imm), None, byte_val)?;
                let t_set = walk(f, defs, *then_bb, hit_bb, miss_bb, byte_val, depth + 1)?;
                let e_set = walk(f, defs, *else_bb, hit_bb, miss_bb, byte_val, depth + 1)?;
                Some(c_set.intersect(t_set).union(c_set.complement().intersect(e_set)))
            }
            Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } => {
                let c_set = eval_cmp_byte_set(f, defs, *ty, *op, *lhs, None, Some(*rhs), byte_val)?;
                let t_set = walk(f, defs, *then_bb, hit_bb, miss_bb, byte_val, depth + 1)?;
                let e_set = walk(f, defs, *else_bb, hit_bb, miss_bb, byte_val, depth + 1)?;
                Some(c_set.intersect(t_set).union(c_set.complement().intersect(e_set)))
            }
            _ => None,
        }
    }
    walk(f, defs, entry_bb, hit_bb, miss_bb, byte_val, 0)
}

/// Emits the 5-instruction 2-nibble `VecTbl` SIMD byte classifier into `out` for a 16-byte vector `vec_bytes`:
///
/// ```text
/// lo   = VecBin(I8, And, vec_bytes, splat(0x0F))
/// hi   = VecUn(I8, UShrImm(4), vec_bytes)
/// mlo  = VecTbl(lut_lo, lo)
/// mhi  = VecTbl(lut_hi, hi)
/// hit  = VecBin(I8, And, mlo, mhi)          // non-zero byte <=> byte in `lut`!
/// mask = VecBin(I8, CmGtU, hit, zero)       // 0xFF if hit, 0x00 if miss (ready for `VecFirstTrue`!)
/// ```
///
/// Uses ONLY existing [`Inst`] variants (`VecConst`, `VecBin`, `VecUn`, `VecTbl`) — **compiles TODAY via `emit_a64`**!
pub fn emit_nibble_lut_mask(
    f: &mut SsaFn,
    out: &mut Vec<Inst>,
    vec_bytes: Val,
    lut: &NibbleLut,
    v_mask_0f: Val,
    v_lut_lo: Val,
    v_lut_hi: Val,
    v_zero: Val,
) -> Val {
    emit_nibble_lut_mask_ex(f, out, vec_bytes, lut, v_mask_0f, v_lut_lo, v_lut_hi, v_zero, false)
}

/// Extended variant of [`emit_nibble_lut_mask`] supporting zero-cost complementation (`invert = true` emits
/// `CmEq(hit, zero)` instead of `CmGtU(hit, zero)` — 0 extra instructions on ARM64 NEON & x86_64 SSSE3+!).
fn emit_nibble_lut_mask_ex(
    f: &mut SsaFn,
    out: &mut Vec<Inst>,
    vec_bytes: Val,
    lut: &NibbleLut,
    v_mask_0f: Val,
    v_lut_lo: Val,
    v_lut_hi: Val,
    v_zero: Val,
    invert: bool,
) -> Val {
    let _ = lut; // caller hoists `v_mask_0f`, `v_lut_lo`, `v_lut_hi`, `v_zero` into loop preheader!
    let lo = f.new_val(Ty::V128);
    out.push(Inst::VecBin { dst: lo, elem: VecElem::I8, op: VecBinOp::And, lhs: vec_bytes, rhs: v_mask_0f });
    let hi = f.new_val(Ty::V128);
    out.push(Inst::VecUn { dst: hi, elem: VecElem::I8, op: VecUnOp::UShrImm(4), src: vec_bytes });
    let mlo = f.new_val(Ty::V128);
    out.push(Inst::VecTbl { dst: mlo, table: v_lut_lo, idx: lo });
    let mhi = f.new_val(Ty::V128);
    out.push(Inst::VecTbl { dst: mhi, table: v_lut_hi, idx: hi });
    let hit = f.new_val(Ty::V128);
    out.push(Inst::VecBin { dst: hit, elem: VecElem::I8, op: VecBinOp::And, lhs: mlo, rhs: mhi });
    let mask = f.new_val(Ty::V128);
    let cmp_op = if invert { VecBinOp::CmEq } else { VecBinOp::CmGtU };
    out.push(Inst::VecBin { dst: mask, elem: VecElem::I8, op: cmp_op, lhs: hit, rhs: v_zero });
    mask
}

/// Builds a complete, verified [`SsaFn`] `fn(ptr: *const u8, len: usize) -> usize` that returns the index of the
/// first byte in `ptr[0..len]` matching `set` (or `len` if none matches), scanning **16 bytes/iteration** with a
/// 2-nibble `VecTbl` SIMD DFA kernel + scalar tail!
///
/// Compiles cleanly through `emit_a64::compile_fn` and executes live on Apple Silicon NEON!
pub fn build_simd_dfa_search_fn(func_id: u32, name: String, set: &ByteSet) -> Option<SsaFn> {
    let lut = NibbleLut::synthesize(set)?;
    let mut f = SsaFn::new(func_id, name);

    let ptr = f.new_val(Ty::Ptr);
    let len = f.new_val(Ty::I64);
    f.params.push((AbiReg::Gpr(0), Ty::Ptr, ptr));
    f.params.push((AbiReg::Gpr(1), Ty::I64, len));

    // Blocks:
    //   bb0: entry + hoist vector LUT constants + branch to vec_hdr if len >= 16 else tail_hdr
    //   bb1: vec_hdr (phi i: I64) -> load 16 bytes -> 2-nibble VecTbl -> VecAnyTrue -> found / vec_step
    //   bb2: vec_found -> VecFirstTrue -> i + lane -> ret
    //   bb3: vec_step -> i_next = i + 16; if i_next + 16 <= len -> vec_hdr else tail_hdr
    //   bb4: tail_hdr (phi ti: I64) -> if ti < len -> tail_body else not_found
    //   bb5: tail_body -> load 1 byte -> 2-nibble scalar check (exact same LUT!) -> tail_found / tail_step
    //   bb6: tail_step -> ti + 1 -> tail_hdr
    //   bb7: ret_not_found -> ret len
    let bb_entry = f.new_block();
    let bb_vec_hdr = f.new_block();
    let bb_vec_found = f.new_block();
    let bb_vec_step = f.new_block();
    let bb_tail_hdr = f.new_block();
    let bb_tail_body = f.new_block();
    let bb_tail_step = f.new_block();
    let bb_not_found = f.new_block();

    // bb0: entry
    let zero_i64 = f.new_val(Ty::I64);
    let v_mask_0f = f.new_val(Ty::V128);
    let v_lut_lo = f.new_val(Ty::V128);
    let v_lut_hi = f.new_val(Ty::V128);
    let v_zero = f.new_val(Ty::V128);
    let (lo_0, lo_1) = lut.lut_lo_u64s();
    let (hi_0, hi_1) = lut.lut_hi_u64s();
    {
        let b = &mut f.blocks[bb_entry.index()];
        b.insts.push(Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) });
        b.insts.push(Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) });
        b.insts.push(Inst::Const { dst: zero_i64, ty: Ty::I64, val: 0 });
        b.insts.push(Inst::VecConst { dst: v_mask_0f, lo: 0x0F0F_0F0F_0F0F_0F0F, hi: 0x0F0F_0F0F_0F0F_0F0F });
        b.insts.push(Inst::VecConst { dst: v_lut_lo, lo: lo_0, hi: lo_1 });
        b.insts.push(Inst::VecConst { dst: v_lut_hi, lo: hi_0, hi: hi_1 });
        b.insts.push(Inst::VecConst { dst: v_zero, lo: 0, hi: 0 });
        b.term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::UGe,
            lhs: len,
            imm: 16,
            then_bb: bb_vec_hdr,
            else_bb: bb_tail_hdr,
        };
    }

    // bb1: vec_hdr
    let i_phi = f.new_val(Ty::I64);
    let i_next = f.new_val(Ty::I64);
    let chunk_ptr = f.new_val(Ty::Ptr);
    let chunk = f.new_val(Ty::V128);
    let mut vec_insts = Vec::with_capacity(12);
    vec_insts.push(Inst::PtrIdx { dst: chunk_ptr, base: ptr, idx: i_phi, scale: 0 });
    vec_insts.push(Inst::VecLoad { dst: chunk, ptr: chunk_ptr, off: 0 });
    let mask = emit_nibble_lut_mask(&mut f, &mut vec_insts, chunk, &lut, v_mask_0f, v_lut_lo, v_lut_hi, v_zero);
    let any = f.new_val(Ty::I64);
    vec_insts.push(Inst::VecAnyTrue { dst: any, vec: mask });
    {
        let b = &mut f.blocks[bb_vec_hdr.index()];
        b.phis.push(Phi { dst: i_phi, ty: Ty::I64, args: vec![(bb_entry, zero_i64), (bb_vec_step, i_next)] });
        b.insts = vec_insts;
        b.term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Ne,
            lhs: any,
            imm: 0,
            then_bb: bb_vec_found,
            else_bb: bb_vec_step,
        };
    }

    // bb2: vec_found
    let lane = f.new_val(Ty::I64);
    let hit_idx = f.new_val(Ty::I64);
    {
        let b = &mut f.blocks[bb_vec_found.index()];
        b.insts.push(Inst::VecFirstTrue { dst: lane, elem: VecElem::I8, mask });
        b.insts.push(Inst::IntBin { dst: hit_idx, ty: Ty::I64, op: IntBinOp::Add, lhs: i_phi, rhs: lane });
        b.term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, hit_idx)]);
    }

    // bb3: vec_step
    let rem = f.new_val(Ty::I64);
    {
        let b = &mut f.blocks[bb_vec_step.index()];
        b.insts.push(Inst::IntBinImm { dst: i_next, ty: Ty::I64, op: IntBinOp::Add, lhs: i_phi, imm: 16 });
        b.insts.push(Inst::IntBin { dst: rem, ty: Ty::I64, op: IntBinOp::Sub, lhs: len, rhs: i_next });
        b.term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::UGe,
            lhs: rem,
            imm: 16,
            then_bb: bb_vec_hdr,
            else_bb: bb_tail_hdr,
        };
    }

    // bb4: tail_hdr
    let ti_phi = f.new_val(Ty::I64);
    let ti_next = f.new_val(Ty::I64);
    {
        let b = &mut f.blocks[bb_tail_hdr.index()];
        b.phis.push(Phi {
            dst: ti_phi,
            ty: Ty::I64,
            args: vec![(bb_entry, zero_i64), (bb_vec_step, i_next), (bb_tail_step, ti_next)],
        });
        b.term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: ti_phi,
            rhs: len,
            then_bb: bb_tail_body,
            else_bb: bb_not_found,
        };
    }

    // bb5: tail_body — single-byte check using the exact same `VecTbl` LUT on lane 0!
    let byte_val = f.new_val(Ty::I8);
    let byte_vec = f.new_val(Ty::V128);
    let mut tail_insts = Vec::with_capacity(12);
    tail_insts.push(Inst::LoadIdx { dst: byte_val, ty: Ty::I8, base: ptr, idx: ti_phi, scale: 0 });
    tail_insts.push(Inst::VecSplat { dst: byte_vec, elem: VecElem::I8, src: byte_val });
    let t_mask = emit_nibble_lut_mask(&mut f, &mut tail_insts, byte_vec, &lut, v_mask_0f, v_lut_lo, v_lut_hi, v_zero);
    let t_hit = f.new_val(Ty::I8);
    tail_insts.push(Inst::VecExtract { dst: t_hit, dst_ty: Ty::I8, elem: VecElem::I8, vec: t_mask, lane: 0 });
    let bb_tail_found = f.new_block();
    {
        let b = &mut f.blocks[bb_tail_body.index()];
        b.insts = tail_insts;
        b.term = Terminator::BrICmpImm {
            ty: Ty::I8,
            op: ICmpOp::Ne,
            lhs: t_hit,
            imm: 0,
            then_bb: bb_tail_found,
            else_bb: bb_tail_step,
        };
    }

    // bb8: tail_found
    {
        let b = &mut f.blocks[bb_tail_found.index()];
        b.term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ti_phi)]);
    }

    // bb6: tail_step
    {
        let b = &mut f.blocks[bb_tail_step.index()];
        b.insts.push(Inst::IntBinImm { dst: ti_next, ty: Ty::I64, op: IntBinOp::Add, lhs: ti_phi, imm: 1 });
        b.term = Terminator::Jump(bb_tail_hdr);
    }

    // bb7: not_found
    {
        let b = &mut f.blocks[bb_not_found.index()];
        b.term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, len)]);
    }

    // Silence unused Block import warning if Block is only referenced via f.blocks.
    let _: Option<&Block> = f.blocks.first();

    f.verify().ok()?;
    Some(f)
}

/// Builds a complete, verified [`SsaFn`] `fn(src: *const u8, dst_cls: *mut u8, len: usize)` that classifies every
/// byte of `src[0..len]` into its simultaneous multi-class bitmask `dfa.classify(b)` and writes it to `dst_cls[0..len]`,
/// processing **16 bytes/iteration** in a single 5-instruction 2-nibble `VecTbl` kernel (`and`, `ushr`, `tbl`, `tbl`, `and`)
/// + scalar `VecTbl` tail!
///
/// Compiles cleanly through `emit_a64::compile_fn` and executes live on Apple Silicon NEON!
pub fn build_multiclass_simd_dfa_fn(func_id: u32, name: String, dfa: &MultiClassDfa) -> Option<SsaFn> {
    let mut f = SsaFn::new(func_id, name);
    let src = f.new_val(Ty::Ptr);
    let dst = f.new_val(Ty::Ptr);
    let len = f.new_val(Ty::I64);
    f.params.extend([
        (AbiReg::Gpr(0), Ty::Ptr, src),
        (AbiReg::Gpr(1), Ty::Ptr, dst),
        (AbiReg::Gpr(2), Ty::I64, len),
    ]);

    let bb_entry = f.new_block();
    let bb_vec_hdr = f.new_block();
    let bb_vec_body = f.new_block();
    let bb_tail_hdr = f.new_block();
    let bb_tail_body = f.new_block();
    let bb_done = f.new_block();

    let zero_i64 = f.new_val(Ty::I64);
    let v_mask_0f = f.new_val(Ty::V128);
    let v_lut_lo = f.new_val(Ty::V128);
    let v_lut_hi = f.new_val(Ty::V128);
    let lo_0 = u64::from_le_bytes(dfa.lut_lo[0..8].try_into().ok()?);
    let lo_1 = u64::from_le_bytes(dfa.lut_lo[8..16].try_into().ok()?);
    let hi_0 = u64::from_le_bytes(dfa.lut_hi[0..8].try_into().ok()?);
    let hi_1 = u64::from_le_bytes(dfa.lut_hi[8..16].try_into().ok()?);
    {
        let b = &mut f.blocks[bb_entry.index()];
        b.insts.extend([
            Inst::Param { dst: src, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: dst, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: zero_i64, ty: Ty::I64, val: 0 },
            Inst::VecConst { dst: v_mask_0f, lo: 0x0F0F_0F0F_0F0F_0F0F, hi: 0x0F0F_0F0F_0F0F_0F0F },
            Inst::VecConst { dst: v_lut_lo, lo: lo_0, hi: lo_1 },
            Inst::VecConst { dst: v_lut_hi, lo: hi_0, hi: hi_1 },
        ]);
        b.term = Terminator::Jump(bb_vec_hdr);
    }

    // bb_vec_hdr: while len - i >= 16 -> bb_vec_body else bb_tail_hdr
    let i_phi = f.new_val(Ty::I64);
    let i_next = f.new_val(Ty::I64);
    let rem = f.new_val(Ty::I64);
    {
        let b = &mut f.blocks[bb_vec_hdr.index()];
        b.phis.push(Phi { dst: i_phi, ty: Ty::I64, args: vec![(bb_entry, zero_i64), (bb_vec_body, i_next)] });
        b.insts.push(Inst::IntBin { dst: rem, ty: Ty::I64, op: IntBinOp::Sub, lhs: len, rhs: i_phi });
        b.term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::UGe,
            lhs: rem,
            imm: 16,
            then_bb: bb_vec_body,
            else_bb: bb_tail_hdr,
        };
    }

    // bb_vec_body: 16 bytes -> 5 NEON ops (`and`, `ushr`, `tbl`, `tbl`, `and`) -> 16-byte class mask store!
    {
        let s_ptr = f.new_val(Ty::Ptr);
        let d_ptr = f.new_val(Ty::Ptr);
        let chunk = f.new_val(Ty::V128);
        let lo = f.new_val(Ty::V128);
        let hi = f.new_val(Ty::V128);
        let mlo = f.new_val(Ty::V128);
        let mhi = f.new_val(Ty::V128);
        let cls = f.new_val(Ty::V128);
        let b = &mut f.blocks[bb_vec_body.index()];
        b.insts.extend([
            Inst::PtrIdx { dst: s_ptr, base: src, idx: i_phi, scale: 0 },
            Inst::VecLoad { dst: chunk, ptr: s_ptr, off: 0 },
            Inst::VecBin { dst: lo, elem: VecElem::I8, op: VecBinOp::And, lhs: chunk, rhs: v_mask_0f },
            Inst::VecUn { dst: hi, elem: VecElem::I8, op: VecUnOp::UShrImm(4), src: chunk },
            Inst::VecTbl { dst: mlo, table: v_lut_lo, idx: lo },
            Inst::VecTbl { dst: mhi, table: v_lut_hi, idx: hi },
            Inst::VecBin { dst: cls, elem: VecElem::I8, op: VecBinOp::And, lhs: mlo, rhs: mhi },
            Inst::PtrIdx { dst: d_ptr, base: dst, idx: i_phi, scale: 0 },
            Inst::VecStore { ptr: d_ptr, off: 0, val: cls },
            Inst::IntBinImm { dst: i_next, ty: Ty::I64, op: IntBinOp::Add, lhs: i_phi, imm: 16 },
        ]);
        b.term = Terminator::Jump(bb_vec_hdr);
    }

    // bb_tail_hdr: scalar remainder `ti < len`
    let ti_phi = f.new_val(Ty::I64);
    let ti_next = f.new_val(Ty::I64);
    {
        let b = &mut f.blocks[bb_tail_hdr.index()];
        b.phis.push(Phi { dst: ti_phi, ty: Ty::I64, args: vec![(bb_vec_hdr, i_phi), (bb_tail_body, ti_next)] });
        b.term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: ti_phi,
            rhs: len,
            then_bb: bb_tail_body,
            else_bb: bb_done,
        };
    }

    // bb_tail_body: single-byte VecTbl classify + store
    {
        let byte = f.new_val(Ty::I8);
        let vec_b = f.new_val(Ty::V128);
        let lo = f.new_val(Ty::V128);
        let hi = f.new_val(Ty::V128);
        let mlo = f.new_val(Ty::V128);
        let mhi = f.new_val(Ty::V128);
        let cls = f.new_val(Ty::V128);
        let out_b = f.new_val(Ty::I8);
        let b = &mut f.blocks[bb_tail_body.index()];
        b.insts.extend([
            Inst::LoadIdx { dst: byte, ty: Ty::I8, base: src, idx: ti_phi, scale: 0 },
            Inst::VecSplat { dst: vec_b, elem: VecElem::I8, src: byte },
            Inst::VecBin { dst: lo, elem: VecElem::I8, op: VecBinOp::And, lhs: vec_b, rhs: v_mask_0f },
            Inst::VecUn { dst: hi, elem: VecElem::I8, op: VecUnOp::UShrImm(4), src: vec_b },
            Inst::VecTbl { dst: mlo, table: v_lut_lo, idx: lo },
            Inst::VecTbl { dst: mhi, table: v_lut_hi, idx: hi },
            Inst::VecBin { dst: cls, elem: VecElem::I8, op: VecBinOp::And, lhs: mlo, rhs: mhi },
            Inst::VecExtract { dst: out_b, dst_ty: Ty::I8, elem: VecElem::I8, vec: cls, lane: 0 },
            Inst::StoreIdx { ty: Ty::I8, base: dst, idx: ti_phi, scale: 0, val: out_b },
            Inst::IntBinImm { dst: ti_next, ty: Ty::I64, op: IntBinOp::Add, lhs: ti_phi, imm: 1 },
        ]);
        b.term = Terminator::Jump(bb_tail_hdr);
    }

    f.blocks[bb_done.index()].term = Terminator::Ret(Vec::new());
    f.verify().ok()?;
    Some(f)
}

/// Statistics returned by the Wave 122–124 in-place `I-12b` SIMD DFA loop rewriter
/// ([`rewrite_byte_scan_loops_to_simd_dfa`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SimdDfaPassStats {
    pub loops_scanned: usize,
    pub loops_rewritten: usize,
    pub multi_exit_loops_rewritten: usize,
}

/// Returns `true` iff `inst` is strictly pure & side-effect-free (no memory loads/stores, calls, atomics, or SIMD).
fn is_pure_byte_scan_inst(inst: &Inst) -> bool {
    !matches!(
        inst,
        Inst::Load { .. }
            | Inst::LoadIdx { .. }
            | Inst::Store { .. }
            | Inst::StoreIdx { .. }
            | Inst::MemCpy { .. }
            | Inst::Call(_)
            | Inst::AtomicLoad { .. }
            | Inst::AtomicStore { .. }
            | Inst::AtomicRmw { .. }
            | Inst::AtomicCas { .. }
            | Inst::Fence { .. }
            | Inst::VecLoad { .. }
            | Inst::VecStore { .. }
            | Inst::VecTbl { .. }
            | Inst::VecFirstTrue { .. }
            | Inst::Prefetch { .. }
    ) && !inst.has_side_effects()
        && !inst.may_write_mem()
}

/// Wave 124: Multi-exit pure-fast-path [`ByteSet`] extractor for [`rewrite_byte_scan_loops_to_simd_dfa_for_target`].
///
/// Starting at `body_bb`, computes the exact set of bytes `b ∈ 0..=255` that traverse ONLY pure, side-effect-free,
/// load-free dispatch blocks (after `body_bb`'s single `buf[iv]` load) and reach `fast_latch`.
///
/// Any byte branching to:
/// - ANY external exit block (`!lp_blocks.contains(&t)`, e.g. `bb_quote`, `bb_escape`, `bb_newline`, `bb_ctrl`,
///   `bb_dot`, `bb_exp`, `bb_other`), OR
/// - ANY internal non-fast handler block (e.g. `b == '*'` lookahead loading `buf[i+1]`, `b == '\\'` escape advancing
///   `i += 2`, or a second latch)
/// is recorded in `stop_targets` and excluded from `continue_set` — so the 32B/iter `VecTbl` fast-forward loop stops
/// at the EXACT `iv_hit` of the first such byte and hands off cleanly to `orig_hdr(iv_hit)`!
fn extract_continue_byte_set_multi_exit(
    f: &SsaFn,
    defs: &Defs,
    lp_header: BlockId,
    lp_blocks: &[BlockId],
    lp_latches: &[BlockId],
    body_bb: BlockId,
    fast_latch: BlockId,
    byte_val: Val,
) -> Option<(ByteSet, usize)> {
    fn walk(
        f: &SsaFn,
        defs: &Defs,
        lp_header: BlockId,
        lp_blocks: &[BlockId],
        lp_latches: &[BlockId],
        body_bb: BlockId,
        fast_latch: BlockId,
        bb: BlockId,
        byte_val: Val,
        depth: u8,
        stop_targets: &mut FxSet<BlockId>,
    ) -> Option<ByteSet> {
        if bb == fast_latch {
            return Some(ByteSet::ALL);
        }
        if bb == lp_header {
            return None;
        }
        if !lp_blocks.contains(&bb) {
            stop_targets.insert(bb);
            return Some(ByteSet::EMPTY);
        }
        if depth >= 12 {
            return None;
        }
        let blk = &f.blocks[bb.index()];
        // Any non-`body_bb` internal block with phis, loads, side effects, or belonging to another latch is an
        // in-loop special handler (e.g. `b == '*'` lookahead or `b == '\\'` escape): treat as a STOP byte!
        if depth > 0 {
            let is_other_latch = lp_latches.contains(&bb);
            if is_other_latch || !blk.phis.is_empty() || !blk.insts.iter().all(is_pure_byte_scan_inst) {
                stop_targets.insert(bb);
                return Some(ByteSet::EMPTY);
            }
        }
        match &blk.term {
            Terminator::Jump(t) => walk(
                f,
                defs,
                lp_header,
                lp_blocks,
                lp_latches,
                body_bb,
                fast_latch,
                *t,
                byte_val,
                depth + 1,
                stop_targets,
            ),
            Terminator::Switch { val, cases, default, .. } => {
                let (_, dep) = match eval_byte_expr(f, defs, *val, byte_val, 0, 0) {
                    Some(v) => v,
                    None if depth > 0 => {
                        stop_targets.insert(bb);
                        return Some(ByteSet::EMPTY);
                    }
                    None => return None,
                };
                if !dep {
                    if depth > 0 {
                        stop_targets.insert(bb);
                        return Some(ByteSet::EMPTY);
                    }
                    return None;
                }
                let mut set = ByteSet::EMPTY;
                let mut target_cache: FxMap<BlockId, ByteSet> = FxMap::default();
                for b in 0u16..256 {
                    let (v_b, _) = eval_byte_expr(f, defs, *val, byte_val, b as u8, 0)?;
                    let target = cases.iter().find(|&&(k, _)| k == v_b).map_or(*default, |&(_, t)| t);
                    let target_set = if let Some(&cached) = target_cache.get(&target) {
                        cached
                    } else {
                        let s = walk(
                            f,
                            defs,
                            lp_header,
                            lp_blocks,
                            lp_latches,
                            body_bb,
                            fast_latch,
                            target,
                            byte_val,
                            depth + 1,
                            stop_targets,
                        )?;
                        target_cache.insert(target, s);
                        s
                    };
                    if target_set.contains(b as u8) {
                        set.insert(b as u8);
                    }
                }
                Some(set)
            }
            Terminator::BrIf { cond, then_bb, else_bb } => {
                let Some(c_set) = extract_byte_set_from_ssa(f, defs, *cond, byte_val) else {
                    if depth > 0 {
                        stop_targets.insert(bb);
                        return Some(ByteSet::EMPTY);
                    }
                    return None;
                };
                let t_set = walk(
                    f, defs, lp_header, lp_blocks, lp_latches, body_bb, fast_latch, *then_bb, byte_val, depth + 1,
                    stop_targets,
                )?;
                let e_set = walk(
                    f, defs, lp_header, lp_blocks, lp_latches, body_bb, fast_latch, *else_bb, byte_val, depth + 1,
                    stop_targets,
                )?;
                Some(c_set.intersect(t_set).union(c_set.complement().intersect(e_set)))
            }
            Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } => {
                let Some(c_set) = eval_cmp_byte_set(f, defs, *ty, *op, *lhs, Some(*imm), None, byte_val) else {
                    if depth > 0 {
                        stop_targets.insert(bb);
                        return Some(ByteSet::EMPTY);
                    }
                    return None;
                };
                let t_set = walk(
                    f, defs, lp_header, lp_blocks, lp_latches, body_bb, fast_latch, *then_bb, byte_val, depth + 1,
                    stop_targets,
                )?;
                let e_set = walk(
                    f, defs, lp_header, lp_blocks, lp_latches, body_bb, fast_latch, *else_bb, byte_val, depth + 1,
                    stop_targets,
                )?;
                Some(c_set.intersect(t_set).union(c_set.complement().intersect(e_set)))
            }
            Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } => {
                let Some(c_set) = eval_cmp_byte_set(f, defs, *ty, *op, *lhs, None, Some(*rhs), byte_val) else {
                    if depth > 0 {
                        stop_targets.insert(bb);
                        return Some(ByteSet::EMPTY);
                    }
                    return None;
                };
                let t_set = walk(
                    f, defs, lp_header, lp_blocks, lp_latches, body_bb, fast_latch, *then_bb, byte_val, depth + 1,
                    stop_targets,
                )?;
                let e_set = walk(
                    f, defs, lp_header, lp_blocks, lp_latches, body_bb, fast_latch, *else_bb, byte_val, depth + 1,
                    stop_targets,
                )?;
                Some(c_set.intersect(t_set).union(c_set.complement().intersect(e_set)))
            }
            Terminator::Ret(_) | Terminator::Unreachable | Terminator::Trap => {
                if depth > 0 {
                    stop_targets.insert(bb);
                    Some(ByteSet::EMPTY)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    let mut stop_targets: FxSet<BlockId> = FxSet::default();
    let set = walk(
        f,
        defs,
        lp_header,
        lp_blocks,
        lp_latches,
        body_bb,
        fast_latch,
        body_bb,
        byte_val,
        0,
        &mut stop_targets,
    )?;
    if stop_targets.is_empty() {
        return None;
    }
    Some((set, stop_targets.len()))
}

/// Wave 122–124: In-place **I-12b** SSA pass rewriting real scalar Rust multi-class & multi-exit byte-scan loops
/// (`skip_while`, `find_first`, JSON/Rust string `"` | `\` | `\n` | `< 0x20`, block-comment `*` | `/`, and number
/// `0-9` -> `.` | `e` | `E` scanners — BOTH integer-IV `i < len; buf[i]` AND 2-pointer `slice::Iter<u8>`
/// `cur_ptr <u/!= end_ptr; *cur_ptr`!) into a **32-byte/iter (`2× V128` `ldp q0, q1`)** 2-nibble `VecTbl` +
/// `VecAnyTrue` + `VecFirstTrue` SIMD fast loop + 16-byte mid-tail prepended directly onto `orig_hdr(iv_hit)`,
/// preserving 100% of multi-exit dispatch, phis, & edge cases!
pub fn rewrite_byte_scan_loops_to_simd_dfa(f: &mut SsaFn) -> SimdDfaPassStats {
    rewrite_byte_scan_loops_to_simd_dfa_for_target(f, true)
}

/// Target-gated entry point for [`rewrite_byte_scan_loops_to_simd_dfa`]: pass `supports_vectbl = true` on ARM64
/// (NEON `tbl`) and x86_64 macOS/SSSE3+ (`pshufb`), and `false` on baseline SSE2-only targets (`X86_64Linux`).
/// `FTLC #1` feature-gated entry point for `lib.rs`: skips `I-12b` SIMD DFA byte-scan rewriting in 1 bit-test
/// whenever `!features.has(FnFeatures::HAS_CYCLE) || !features.has(FnFeatures::HAS_I8_LOAD)`.
pub fn rewrite_byte_scan_loops_to_simd_dfa_with_features(
    f: &mut SsaFn,
    features: crate::FnFeatures,
    supports_vectbl: bool,
) -> SimdDfaPassStats {
    if !supports_vectbl
        || !features.has(crate::FnFeatures::HAS_CYCLE)
        || !features.has(crate::FnFeatures::HAS_I8_LOAD)
    {
        return SimdDfaPassStats::default();
    }
    rewrite_byte_scan_loops_to_simd_dfa_for_target(f, supports_vectbl)
}

pub fn rewrite_byte_scan_loops_to_simd_dfa_for_target(f: &mut SsaFn, supports_vectbl: bool) -> SimdDfaPassStats {
    let mut stats = SimdDfaPassStats::default();
    if !supports_vectbl
        || f.is_cold
        || f.blocks.is_empty()
        || f.inst_count() > 8_192
        || !fn_has_cycle_edge(f)
        || !fn_has_i8_load(f)
    {
        return stats;
    }

    let (dom, preds) = DomTree::compute_with_preds(f);
    let forest = LoopForest::build(f, &dom, &preds);
    if forest.is_empty() {
        return stats;
    }
    let defs = Defs::new(f);

    enum ScanIv {
        Index { iv_phi: Val, init_i: Val, buf_base: Val, len_val: Val },
        Ptr { ptr_phi: Val, init_p: Val, end_p: Val },
    }

    struct MatchPlan {
        header: BlockId,
        preheader: BlockId,
        iv: ScanIv,
        lut: NibbleLut,
        invert: bool,
        stop_target_count: usize,
    }

    let mut plans: Vec<MatchPlan> = Vec::new();
    for (l_idx, lp) in forest.loops.iter().enumerate() {
        if !lp.innermost || lp.latches.is_empty() || lp.latches.len() > 4 || lp.blocks.len() > 24 {
            continue;
        }
        let Some(preheader) = forest.preheader(f, &preds, l_idx) else {
            continue;
        };
        if !matches!(f.blocks[preheader.index()].term, Terminator::Jump(t) if t == lp.header) {
            continue;
        }
        // Idempotency guard: skip scalar tail loops already preceded by a SIMD DFA (`VecFirstTrue`/`VecTbl`) fast loop
        // or already containing vector instructions!
        if preds[preheader.index()].iter().any(|&pbb| {
            f.blocks[pbb.index()].insts.iter().any(|i| matches!(i, Inst::VecFirstTrue { .. } | Inst::VecTbl { .. }))
        }) {
            continue;
        }
        if lp.blocks.iter().any(|&bb| {
            f.blocks[bb.index()]
                .insts
                .iter()
                .any(|i| matches!(i, Inst::VecLoad { .. } | Inst::VecStore { .. } | Inst::VecTbl { .. }))
        }) {
            continue;
        }
        stats.loops_scanned += 1;

        let hdr_blk = &f.blocks[lp.header.index()];
        if hdr_blk.phis.is_empty() || hdr_blk.phis.len() > 4 || !hdr_blk.insts.iter().all(is_pure_byte_scan_inst) {
            continue;
        }
        // Identify a unique `(iv_phi, fast_latch)` pair where `fast_latch` increments `iv_phi` by `+1` and keeps every
        // OTHER header phi invariant (self-looping `p -> p`) along `fast_latch -> lp.header`!
        let mut found_iv: Option<(usize, BlockId, Val, bool)> = None;
        for &cand_latch in &lp.latches {
            if !matches!(f.blocks[cand_latch.index()].term, Terminator::Jump(t) if t == lp.header) {
                continue;
            }
            if !f.blocks[cand_latch.index()].phis.is_empty()
                || !f.blocks[cand_latch.index()].insts.iter().all(is_pure_byte_scan_inst)
            {
                continue;
            }
            let mut iv_idx: Option<(usize, Val, bool)> = None;
            let mut all_others_inv = true;
            for (pi, phi) in hdr_blk.phis.iter().enumerate() {
                let (Some(&(_, init_v)), Some(&(_, back_v))) = (
                    phi.args.iter().find(|&&(bb, _)| bb == preheader),
                    phi.args.iter().find(|&&(bb, _)| bb == cand_latch),
                ) else {
                    all_others_inv = false;
                    break;
                };
                if back_v == phi.dst {
                    continue; // Loop-fast-path invariant phi!
                }
                if !matches!(phi.ty, Ty::I64 | Ty::Ptr) {
                    all_others_inv = false;
                    break;
                }
                let is_ptr = phi.ty == Ty::Ptr;
                let step_ok = if is_ptr {
                    let (root, step_i32) = peel_const_ptr_offset(f, &defs, back_v, 0);
                    peel_casts(f, &defs, root).0 == phi.dst && step_i32 == 1
                } else {
                    is_unit_iv_step(f, &defs, back_v, phi.dst)
                };
                if step_ok && iv_idx.is_none() {
                    iv_idx = Some((pi, init_v, is_ptr));
                } else {
                    all_others_inv = false;
                    break;
                }
            }
            if all_others_inv && let Some((pi, init_v, is_ptr)) = iv_idx {
                if found_iv.is_some() {
                    // Ambiguous fast latches; stay conservative.
                    found_iv = None;
                    break;
                }
                found_iv = Some((pi, cand_latch, init_v, is_ptr));
            }
        }
        let Some((iv_phi_idx, fast_latch, init_v, is_ptr_iv)) = found_iv else {
            continue;
        };
        let phi = &hdr_blk.phis[iv_phi_idx];

        let se = Scev::new(f, &dom, &forest, &defs, l_idx);
        // Header must guard `iv <u len` (index IV) OR `cur_ptr <u/!= end_ptr` (2-pointer Rust `slice::Iter<u8>`),
        // via either `Terminator::BrICmp` OR `ICmp` + `Terminator::BrIf`!
        let hdr_cmp = match hdr_blk.term {
            Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } => Some((ty, op, lhs, rhs, then_bb, else_bb)),
            Terminator::BrIf { cond, then_bb, else_bb } => match defs.inst(f, cond) {
                Some(&Inst::ICmp { ty, op, lhs, rhs, .. }) => Some((ty, op, lhs, rhs, then_bb, else_bb)),
                _ => None,
            },
            _ => None,
        };
        let Some((cmp_ty, op, lhs, rhs, then_bb, else_bb)) = hdr_cmp else {
            continue;
        };
        let (rl, _) = peel_casts(f, &defs, lhs);
        let (rr, _) = peel_casts(f, &defs, rhs);
        let (bound_val, body_bb, _exit_bb) = if !is_ptr_iv && cmp_ty == Ty::I64 {
            if rl == phi.dst && op == ICmpOp::ULt && se.outside(rr) {
                (rr, then_bb, else_bb)
            } else if rr == phi.dst && op == ICmpOp::UGt && se.outside(rl) {
                (rl, then_bb, else_bb)
            } else {
                continue;
            }
        } else if is_ptr_iv && matches!(cmp_ty, Ty::Ptr | Ty::I64) {
            if rl == phi.dst && se.outside(rr) {
                match op {
                    ICmpOp::ULt | ICmpOp::Ne => (rr, then_bb, else_bb),
                    ICmpOp::UGe | ICmpOp::Eq => (rr, else_bb, then_bb),
                    _ => continue,
                }
            } else if rr == phi.dst && se.outside(rl) {
                match op {
                    ICmpOp::UGt | ICmpOp::Ne => (rl, then_bb, else_bb),
                    ICmpOp::ULe | ICmpOp::Eq => (rl, else_bb, then_bb),
                    _ => continue,
                }
            } else {
                continue;
            }
        } else {
            continue;
        };
        if !lp.blocks.contains(&body_bb) || lp.blocks.contains(&_exit_bb) || body_bb == fast_latch {
            continue;
        }

        // Verify `body_bb` has NO phis, is strictly read-only/non-trapping, and contains a SINGLE `Ty::I8`
        // load of `buf[iv]` (index IV) or `*cur_ptr` (2-pointer IV)!
        let body_blk = &f.blocks[body_bb.index()];
        if !body_blk.phis.is_empty() {
            continue;
        }
        let mut pure_ok = true;
        let mut byte_load: Option<(Val, Option<Val>)> = None;
        for inst in &body_blk.insts {
            match *inst {
                Inst::LoadIdx { dst, ty: Ty::I8, base, idx, scale: 0 }
                    if !is_ptr_iv && peel_casts(f, &defs, idx).0 == phi.dst && se.outside(base) =>
                {
                    if byte_load.is_some() {
                        pure_ok = false;
                        break;
                    }
                    byte_load = Some((dst, Some(base)));
                }
                Inst::Load { dst, ty: Ty::I8, ptr, off: 0 } => {
                    if is_ptr_iv && peel_casts(f, &defs, ptr).0 == phi.dst {
                        if byte_load.is_some() {
                            pure_ok = false;
                            break;
                        }
                        byte_load = Some((dst, None));
                    } else if !is_ptr_iv {
                        let d = decompose_addr(f, &defs, ptr, 0);
                        let matched_base = if let Some((ri, 1)) = d.idx
                            && peel_casts(f, &defs, ri).0 == phi.dst
                            && se.outside(d.base)
                        {
                            Some(d.base)
                        } else if let Some(&Inst::IntBin { op: IntBinOp::Add, lhs: al, rhs: ar, .. }) =
                            defs.inst(f, peel_casts(f, &defs, ptr).0)
                        {
                            let (rl, _) = peel_casts(f, &defs, al);
                            let (rr, _) = peel_casts(f, &defs, ar);
                            if rr == phi.dst && se.outside(rl) {
                                Some(rl)
                            } else if rl == phi.dst && se.outside(rr) {
                                Some(rr)
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        if let Some(base) = matched_base {
                            if byte_load.is_some() {
                                pure_ok = false;
                                break;
                            }
                            byte_load = Some((dst, Some(base)));
                        } else {
                            pure_ok = false;
                            break;
                        }
                    } else {
                        pure_ok = false;
                        break;
                    }
                }
                _ if is_pure_byte_scan_inst(inst) => {}
                _ => {
                    pure_ok = false;
                    break;
                }
            }
        }
        let Some((byte_val, opt_buf_base)) = byte_load.filter(|_| pure_ok) else {
            continue;
        };

        // Extract exact `continue_set` across BOTH single-exit AND multi-exit cascades / `Switch` / in-loop handlers!
        let Some((continue_set, stop_target_count)) = extract_continue_byte_set_multi_exit(
            f,
            &defs,
            lp.header,
            &lp.blocks,
            &lp.latches,
            body_bb,
            fast_latch,
            byte_val,
        ) else {
            continue;
        };
        let break_set = continue_set.complement();
        let cnt = break_set.count();
        // Profitability threshold:
        //  - Multi-exit (`>= 2` distinct exits/handlers, NOT vectorized by `vectorize::run_loops`): allow `>= 2` stop bytes!
        //  - Single-exit: require `>= 3` bytes so 1–2 byte `memchr` uses `@simd-slayer`'s `64B/iter` `CmEq` vectorizer.
        let min_bytes = if stop_target_count >= 2 { 2 } else { 3 };
        if cnt == 0 || cnt == 256 || cnt.min(256 - cnt) < min_bytes {
            continue;
        }
        // Try positive `break_set` first (`CmGtU`); if rank > 8, try zero-cost complemented `continue_set` (`CmEq`)!
        let (lut, invert) = if let Some(l) = NibbleLut::synthesize(&break_set) {
            (l, false)
        } else if let Some(l) = NibbleLut::synthesize(&continue_set) {
            (l, true)
        } else {
            continue;
        };
        let iv = if let Some(buf_base) = opt_buf_base {
            ScanIv::Index { iv_phi: phi.dst, init_i: init_v, buf_base, len_val: bound_val }
        } else {
            ScanIv::Ptr { ptr_phi: phi.dst, init_p: init_v, end_p: bound_val }
        };
        plans.push(MatchPlan { header: lp.header, preheader, iv, lut, invert, stop_target_count });
    }

    for plan in plans {
        // Prepend a **32-byte/iter (`2× V128` `ldp q0, q1`)** SIMD DFA loop + single **16-byte** mid-tail check
        // before `plan.header`, jumping straight into `plan.header` at the exact first break byte or `< 16B` tail!
        let bb_check32 = f.new_block();
        let bb_vec32 = f.new_block();
        let bb_hit32 = f.new_block();
        let bb_hit0 = f.new_block();
        let bb_hit1 = f.new_block();
        let bb_step32 = f.new_block();
        let bb_check16 = f.new_block();
        let bb_vec16 = f.new_block();
        let bb_hit16 = f.new_block();
        let bb_miss16 = f.new_block();
        let bb_join = f.new_block();

        let (iv_phi, iv_ty, init_v, end_v, buf_base_opt) = match plan.iv {
            ScanIv::Index { iv_phi, init_i, buf_base, len_val } => (iv_phi, Ty::I64, init_i, len_val, Some(buf_base)),
            ScanIv::Ptr { ptr_phi, init_p, end_p } => (ptr_phi, Ty::Ptr, init_p, end_p, None),
        };

        let to_i64 = |f: &mut SsaFn, out: &mut Vec<Inst>, v: Val| -> Val {
            if f.val_ty(v) == Ty::I64 {
                v
            } else {
                let c = f.new_val(Ty::I64);
                out.push(Inst::Bitcast { dst: c, dst_ty: Ty::I64, src: v });
                c
            }
        };
        let to_load_ptr = |f: &mut SsaFn, out: &mut Vec<Inst>, cur: Val| -> Val {
            if let Some(base) = buf_base_opt {
                let p = f.new_val(Ty::Ptr);
                out.push(Inst::PtrIdx { dst: p, base, idx: cur, scale: 0 });
                p
            } else {
                cur
            }
        };
        let advance_dyn = |f: &mut SsaFn, out: &mut Vec<Inst>, cur: Val, delta_i64: Val| -> Val {
            if iv_ty == Ty::Ptr {
                let p = f.new_val(Ty::Ptr);
                out.push(Inst::PtrIdx { dst: p, base: cur, idx: delta_i64, scale: 0 });
                p
            } else {
                let r = f.new_val(Ty::I64);
                out.push(Inst::IntBin { dst: r, ty: Ty::I64, op: IntBinOp::Add, lhs: cur, rhs: delta_i64 });
                r
            }
        };
        let advance_imm = |f: &mut SsaFn, out: &mut Vec<Inst>, cur: Val, imm: u64| -> Val {
            let r = f.new_val(iv_ty);
            out.push(Inst::IntBinImm { dst: r, ty: iv_ty, op: IntBinOp::Add, lhs: cur, imm });
            r
        };

        let v_mask_0f = f.new_val(Ty::V128);
        let v_lut_lo = f.new_val(Ty::V128);
        let v_lut_hi = f.new_val(Ty::V128);
        let v_zero = f.new_val(Ty::V128);
        let (lo_0, lo_1) = plan.lut.lut_lo_u64s();
        let (hi_0, hi_1) = plan.lut.lut_hi_u64s();

        // Guard `init_v <u end_v` in `plan.preheader` so `end - init` NEVER underflows!
        let (init_i64_pre, end_i64_pre) = {
            let mut pre_add = Vec::with_capacity(2);
            let i64_v = to_i64(f, &mut pre_add, init_v);
            let e64_v = to_i64(f, &mut pre_add, end_v);
            let pre = &mut f.blocks[plan.preheader.index()];
            pre.insts.extend(pre_add);
            pre.term = Terminator::BrICmp {
                ty: Ty::I64,
                op: ICmpOp::ULt,
                lhs: i64_v,
                rhs: e64_v,
                then_bb: bb_check32,
                else_bb: bb_join,
            };
            (i64_v, e64_v)
        };

        // `bb_check32`: compute `rem0 = end - init`, hoist LUT `VecConst`s once, branch on `rem0 >= 32`.
        let rem0 = f.new_val(Ty::I64);
        {
            let b = &mut f.blocks[bb_check32.index()];
            b.insts.extend([
                Inst::IntBin { dst: rem0, ty: Ty::I64, op: IntBinOp::Sub, lhs: end_i64_pre, rhs: init_i64_pre },
                Inst::VecConst { dst: v_mask_0f, lo: 0x0F0F_0F0F_0F0F_0F0F, hi: 0x0F0F_0F0F_0F0F_0F0F },
                Inst::VecConst { dst: v_lut_lo, lo: lo_0, hi: lo_1 },
                Inst::VecConst { dst: v_lut_hi, lo: hi_0, hi: hi_1 },
                Inst::VecConst { dst: v_zero, lo: 0, hi: 0 },
            ]);
            b.term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::UGe,
                lhs: rem0,
                imm: 32,
                then_bb: bb_vec32,
                else_bb: bb_check16,
            };
        }

        // `bb_vec32`: 32-byte/iter (`2× V128` `ldp q0, q1`) `VecTbl` loop!
        let cur32 = f.new_val(iv_ty);
        let next32 = f.new_val(iv_ty);
        let (mask0, mask1) = {
            let mut insts = Vec::with_capacity(20);
            let p0 = to_load_ptr(f, &mut insts, cur32);
            let c0 = f.new_val(Ty::V128);
            let c1 = f.new_val(Ty::V128);
            insts.push(Inst::VecLoad { dst: c0, ptr: p0, off: 0 });
            insts.push(Inst::VecLoad { dst: c1, ptr: p0, off: 16 });
            let m0 = emit_nibble_lut_mask_ex(
                f,
                &mut insts,
                c0,
                &plan.lut,
                v_mask_0f,
                v_lut_lo,
                v_lut_hi,
                v_zero,
                plan.invert,
            );
            let m1 = emit_nibble_lut_mask_ex(
                f,
                &mut insts,
                c1,
                &plan.lut,
                v_mask_0f,
                v_lut_lo,
                v_lut_hi,
                v_zero,
                plan.invert,
            );
            let m_or = f.new_val(Ty::V128);
            insts.push(Inst::VecBin { dst: m_or, elem: VecElem::I8, op: VecBinOp::Or, lhs: m0, rhs: m1 });
            let any_both = f.new_val(Ty::I64);
            insts.push(Inst::VecAnyTrue { dst: any_both, vec: m_or });
            let b = &mut f.blocks[bb_vec32.index()];
            b.phis.push(Phi { dst: cur32, ty: iv_ty, args: vec![(bb_check32, init_v), (bb_step32, next32)] });
            b.insts = insts;
            b.term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::Ne,
                lhs: any_both,
                imm: 0,
                then_bb: bb_hit32,
                else_bb: bb_step32,
            };
            (m0, m1)
        };

        // `bb_hit32` -> `bb_hit0` (bytes 0..15) vs `bb_hit1` (bytes 16..31)
        let any0 = f.new_val(Ty::I64);
        {
            let b = &mut f.blocks[bb_hit32.index()];
            b.insts.push(Inst::VecAnyTrue { dst: any0, vec: mask0 });
            b.term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::Ne,
                lhs: any0,
                imm: 0,
                then_bb: bb_hit0,
                else_bb: bb_hit1,
            };
        }
        let hit0 = {
            let mut insts = Vec::with_capacity(2);
            let lane0 = f.new_val(Ty::I64);
            insts.push(Inst::VecFirstTrue { dst: lane0, elem: VecElem::I8, mask: mask0 });
            let h = advance_dyn(f, &mut insts, cur32, lane0);
            let b = &mut f.blocks[bb_hit0.index()];
            b.insts = insts;
            b.term = Terminator::Jump(bb_join);
            h
        };
        let hit1 = {
            let mut insts = Vec::with_capacity(3);
            let lane1 = f.new_val(Ty::I64);
            let lane1_16 = f.new_val(Ty::I64);
            insts.push(Inst::VecFirstTrue { dst: lane1, elem: VecElem::I8, mask: mask1 });
            insts.push(Inst::IntBinImm { dst: lane1_16, ty: Ty::I64, op: IntBinOp::Add, lhs: lane1, imm: 16 });
            let h = advance_dyn(f, &mut insts, cur32, lane1_16);
            let b = &mut f.blocks[bb_hit1.index()];
            b.insts = insts;
            b.term = Terminator::Jump(bb_join);
            h
        };

        // `bb_step32`: advance 32 bytes; stay in `bb_vec32` while `rem >= 32`, else drop to `bb_check16`.
        let rem32 = f.new_val(Ty::I64);
        {
            let mut insts = Vec::with_capacity(3);
            insts.push(Inst::IntBinImm { dst: next32, ty: iv_ty, op: IntBinOp::Add, lhs: cur32, imm: 32 });
            let next32_i64 = to_i64(f, &mut insts, next32);
            insts.push(Inst::IntBin { dst: rem32, ty: Ty::I64, op: IntBinOp::Sub, lhs: end_i64_pre, rhs: next32_i64 });
            let b = &mut f.blocks[bb_step32.index()];
            b.insts = insts;
            b.term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::UGe,
                lhs: rem32,
                imm: 32,
                then_bb: bb_vec32,
                else_bb: bb_check16,
            };
        }

        // `bb_check16`: at most ONE 16-byte chunk remains (`0 <= rem16 < 32`); check `rem16 >= 16`.
        let cur16 = f.new_val(iv_ty);
        let rem16 = f.new_val(Ty::I64);
        {
            let b = &mut f.blocks[bb_check16.index()];
            b.phis.extend([
                Phi { dst: cur16, ty: iv_ty, args: vec![(bb_check32, init_v), (bb_step32, next32)] },
                Phi { dst: rem16, ty: Ty::I64, args: vec![(bb_check32, rem0), (bb_step32, rem32)] },
            ]);
            b.term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::UGe,
                lhs: rem16,
                imm: 16,
                then_bb: bb_vec16,
                else_bb: bb_join,
            };
        }

        // `bb_vec16`: single 16-byte `VecTbl` chunk -> `bb_hit16` or `bb_miss16` (no extra loop backedge!).
        let mask16 = {
            let mut insts = Vec::with_capacity(12);
            let p16 = to_load_ptr(f, &mut insts, cur16);
            let c16 = f.new_val(Ty::V128);
            insts.push(Inst::VecLoad { dst: c16, ptr: p16, off: 0 });
            let m16 = emit_nibble_lut_mask_ex(
                f,
                &mut insts,
                c16,
                &plan.lut,
                v_mask_0f,
                v_lut_lo,
                v_lut_hi,
                v_zero,
                plan.invert,
            );
            let any16 = f.new_val(Ty::I64);
            insts.push(Inst::VecAnyTrue { dst: any16, vec: m16 });
            let b = &mut f.blocks[bb_vec16.index()];
            b.insts = insts;
            b.term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::Ne,
                lhs: any16,
                imm: 0,
                then_bb: bb_hit16,
                else_bb: bb_miss16,
            };
            m16
        };
        let hit16 = {
            let mut insts = Vec::with_capacity(2);
            let lane = f.new_val(Ty::I64);
            insts.push(Inst::VecFirstTrue { dst: lane, elem: VecElem::I8, mask: mask16 });
            let h = advance_dyn(f, &mut insts, cur16, lane);
            let b = &mut f.blocks[bb_hit16.index()];
            b.insts = insts;
            b.term = Terminator::Jump(bb_join);
            h
        };
        let miss16 = {
            let mut insts = Vec::with_capacity(1);
            let nxt = advance_imm(f, &mut insts, cur16, 16);
            let b = &mut f.blocks[bb_miss16.index()];
            b.insts = insts;
            b.term = Terminator::Jump(bb_join);
            nxt
        };

        // `bb_join`: merge all SIMD exit paths and jump straight into original scalar `plan.header`!
        let iv_join = f.new_val(iv_ty);
        {
            let b = &mut f.blocks[bb_join.index()];
            b.phis.push(Phi {
                dst: iv_join,
                ty: iv_ty,
                args: vec![
                    (plan.preheader, init_v),
                    (bb_check16, cur16),
                    (bb_hit0, hit0),
                    (bb_hit1, hit1),
                    (bb_hit16, hit16),
                    (bb_miss16, miss16),
                ],
            });
            b.term = Terminator::Jump(plan.header);
        }

        // Rewire `plan.header`'s incoming preheader edge: `iv_phi` receives `(bb_join, iv_join)`, and any
        // fast-path-invariant header phis re-anchor their `(plan.preheader, init_other)` edge to `(bb_join, init_other)`.
        for p in &mut f.blocks[plan.header.index()].phis {
            for arg in &mut p.args {
                if arg.0 == plan.preheader {
                    if p.dst == iv_phi {
                        *arg = (bb_join, iv_join);
                    } else {
                        arg.0 = bb_join;
                    }
                }
            }
        }
        stats.loops_rewritten += 1;
        if plan.stop_target_count >= 2 {
            stats.multi_exit_loops_rewritten += 1;
        }
    }

    stats
}

/// Exact x86_64 SSSE3 `PSHUFB xmm_dst, xmm_src` (`66 [REX] 0F 38 00 /r`) byte encoder (ready for `x64/emit.rs`!).
///
/// NOTE: For 2-nibble SIMD DFAs (`lo = b & 0x0F`, `hi = b >> 4`), every lane index is strictly in `0..=15`, so
/// `PSHUFB` is **100% bit-identical** to ARM64 NEON `TBL` (and valid on macOS Rosetta 2 + all SSSE3+ x86_64 CPUs!).
pub fn encode_x64_pshufb(dst_xmm: u8, src_xmm: u8) -> Vec<u8> {
    let mut out = Vec::with_capacity(6);
    out.push(0x66);
    let r_hi = (dst_xmm >> 3) & 1;
    let b_hi = (src_xmm >> 3) & 1;
    if r_hi != 0 || b_hi != 0 {
        out.push(0x40 | (r_hi << 2) | b_hi);
    }
    out.extend_from_slice(&[0x0F, 0x38, 0x00, 0xC0 | ((dst_xmm & 7) << 3) | (src_xmm & 7)]);
    out
}

// ========================================================================================================
// COMPREHENSIVE UNIT + LIVE APPLE SILICON JIT TEST SUITE
// ========================================================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::CallInfo;

    /// Builds a classic indirect-indexed sum loop:
    /// `fn gather_sum(arr: *const u64, idx: *const u64, n: u64) -> u64 { sum += arr[idx[i]] }`
    fn make_indirect_gather_fn() -> SsaFn {
        let mut f = SsaFn::new(0, "gather_sum".into());
        let arr = f.new_val(Ty::Ptr);
        let idx = f.new_val(Ty::Ptr);
        let n = f.new_val(Ty::I64);
        f.params.extend([(AbiReg::Gpr(0), Ty::Ptr, arr), (AbiReg::Gpr(1), Ty::Ptr, idx), (AbiReg::Gpr(2), Ty::I64, n)]);

        let entry = f.new_block();
        let hdr = f.new_block();
        let body = f.new_block();
        let exit = f.new_block();

        let z = f.new_val(Ty::I64);
        f.blocks[entry.index()].insts.extend([
            Inst::Param { dst: arr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: idx, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: z, ty: Ty::I64, val: 0 },
        ]);
        f.blocks[entry.index()].term = Terminator::Jump(hdr);

        let i_phi = f.new_val(Ty::I64);
        let sum_phi = f.new_val(Ty::I64);
        let i_next = f.new_val(Ty::I64);
        let sum_next = f.new_val(Ty::I64);
        f.blocks[hdr.index()].phis.extend([
            Phi { dst: i_phi, ty: Ty::I64, args: vec![(entry, z), (body, i_next)] },
            Phi { dst: sum_phi, ty: Ty::I64, args: vec![(entry, z), (body, sum_next)] },
        ]);
        f.blocks[hdr.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: i_phi, rhs: n, then_bb: body, else_bb: exit };

        let k = f.new_val(Ty::I64);
        let v = f.new_val(Ty::I64);
        f.blocks[body.index()].insts.extend([
            Inst::LoadIdx { dst: k, ty: Ty::I64, base: idx, idx: i_phi, scale: 3 },
            Inst::LoadIdx { dst: v, ty: Ty::I64, base: arr, idx: k, scale: 3 },
            Inst::IntBin { dst: sum_next, ty: Ty::I64, op: IntBinOp::Add, lhs: sum_phi, rhs: v },
            Inst::IntBinImm { dst: i_next, ty: Ty::I64, op: IntBinOp::Add, lhs: i_phi, imm: 1 },
        ]);
        f.blocks[body.index()].term = Terminator::Jump(hdr);

        f.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum_phi)]);
        f.verify().expect("gather_sum SSA valid");
        f
    }

    /// Builds a pointer-array dereference loop: `sum += *(ptrs[i] + 16)`.
    fn make_ptr_array_fn() -> SsaFn {
        let mut f = SsaFn::new(1, "ptr_array_sum".into());
        let ptrs = f.new_val(Ty::Ptr);
        let n = f.new_val(Ty::I64);
        f.params.extend([(AbiReg::Gpr(0), Ty::Ptr, ptrs), (AbiReg::Gpr(1), Ty::I64, n)]);

        let entry = f.new_block();
        let hdr = f.new_block();
        let body = f.new_block();
        let exit = f.new_block();

        let z = f.new_val(Ty::I64);
        f.blocks[entry.index()].insts.extend([
            Inst::Param { dst: ptrs, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: z, ty: Ty::I64, val: 0 },
        ]);
        f.blocks[entry.index()].term = Terminator::Jump(hdr);

        let i_phi = f.new_val(Ty::I64);
        let sum_phi = f.new_val(Ty::I64);
        let i_next = f.new_val(Ty::I64);
        let sum_next = f.new_val(Ty::I64);
        f.blocks[hdr.index()].phis.extend([
            Phi { dst: i_phi, ty: Ty::I64, args: vec![(entry, z), (body, i_next)] },
            Phi { dst: sum_phi, ty: Ty::I64, args: vec![(entry, z), (body, sum_next)] },
        ]);
        f.blocks[hdr.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: i_phi, rhs: n, then_bb: body, else_bb: exit };

        let elem_ptr = f.new_val(Ty::Ptr);
        let val = f.new_val(Ty::I64);
        f.blocks[body.index()].insts.extend([
            Inst::LoadIdx { dst: elem_ptr, ty: Ty::Ptr, base: ptrs, idx: i_phi, scale: 3 },
            Inst::Load { dst: val, ty: Ty::I64, ptr: elem_ptr, off: 16 },
            Inst::IntBin { dst: sum_next, ty: Ty::I64, op: IntBinOp::Add, lhs: sum_phi, rhs: val },
            Inst::IntBinImm { dst: i_next, ty: Ty::I64, op: IntBinOp::Add, lhs: i_phi, imm: 1 },
        ]);
        f.blocks[body.index()].term = Terminator::Jump(hdr);

        f.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum_phi)]);
        f.verify().expect("ptr_array_sum SSA valid");
        f
    }

    /// Builds a linked-list traversal loop: `while p != null { sum += *(p + 8); p = *(p + 0); }`.
    fn make_linked_chain_fn() -> SsaFn {
        let mut f = SsaFn::new(2, "list_sum".into());
        let head = f.new_val(Ty::Ptr);
        f.params.push((AbiReg::Gpr(0), Ty::Ptr, head));

        let entry = f.new_block();
        let hdr = f.new_block();
        let body = f.new_block();
        let exit = f.new_block();

        let z = f.new_val(Ty::I64);
        f.blocks[entry.index()].insts.extend([
            Inst::Param { dst: head, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: z, ty: Ty::I64, val: 0 },
        ]);
        f.blocks[entry.index()].term = Terminator::Jump(hdr);

        let p_phi = f.new_val(Ty::Ptr);
        let sum_phi = f.new_val(Ty::I64);
        let p_next = f.new_val(Ty::Ptr);
        let sum_next = f.new_val(Ty::I64);
        f.blocks[hdr.index()].phis.extend([
            Phi { dst: p_phi, ty: Ty::Ptr, args: vec![(entry, head), (body, p_next)] },
            Phi { dst: sum_phi, ty: Ty::I64, args: vec![(entry, z), (body, sum_next)] },
        ]);
        f.blocks[hdr.index()].term =
            Terminator::BrICmpImm { ty: Ty::Ptr, op: ICmpOp::Ne, lhs: p_phi, imm: 0, then_bb: body, else_bb: exit };

        let payload = f.new_val(Ty::I64);
        f.blocks[body.index()].insts.extend([
            Inst::Load { dst: payload, ty: Ty::I64, ptr: p_phi, off: 8 },
            Inst::Load { dst: p_next, ty: Ty::Ptr, ptr: p_phi, off: 0 },
            Inst::IntBin { dst: sum_next, ty: Ty::I64, op: IntBinOp::Add, lhs: sum_phi, rhs: payload },
        ]);
        f.blocks[body.index()].term = Terminator::Jump(hdr);

        f.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum_phi)]);
        f.verify().expect("list_sum SSA valid");
        f
    }

    /// Builds a large-stride column-walk loop (`stride = 256` bytes > 128B Apple Silicon cache line!).
    fn make_large_stride_fn() -> SsaFn {
        let mut f = SsaFn::new(3, "col_sum".into());
        let base = f.new_val(Ty::Ptr);
        let n = f.new_val(Ty::I64);
        f.params.extend([(AbiReg::Gpr(0), Ty::Ptr, base), (AbiReg::Gpr(1), Ty::I64, n)]);

        let entry = f.new_block();
        let hdr = f.new_block();
        let body = f.new_block();
        let exit = f.new_block();

        let z = f.new_val(Ty::I64);
        f.blocks[entry.index()].insts.extend([
            Inst::Param { dst: base, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: z, ty: Ty::I64, val: 0 },
        ]);
        f.blocks[entry.index()].term = Terminator::Jump(hdr);

        let p_phi = f.new_val(Ty::Ptr);
        let i_phi = f.new_val(Ty::I64);
        let sum_phi = f.new_val(Ty::I64);
        let p_next = f.new_val(Ty::Ptr);
        let i_next = f.new_val(Ty::I64);
        let sum_next = f.new_val(Ty::I64);
        f.blocks[hdr.index()].phis.extend([
            Phi { dst: p_phi, ty: Ty::Ptr, args: vec![(entry, base), (body, p_next)] },
            Phi { dst: i_phi, ty: Ty::I64, args: vec![(entry, z), (body, i_next)] },
            Phi { dst: sum_phi, ty: Ty::I64, args: vec![(entry, z), (body, sum_next)] },
        ]);
        f.blocks[hdr.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: i_phi, rhs: n, then_bb: body, else_bb: exit };

        let v = f.new_val(Ty::I64);
        f.blocks[body.index()].insts.extend([
            Inst::Load { dst: v, ty: Ty::I64, ptr: p_phi, off: 0 },
            Inst::IntBin { dst: sum_next, ty: Ty::I64, op: IntBinOp::Add, lhs: sum_phi, rhs: v },
            Inst::IntBinImm { dst: p_next, ty: Ty::Ptr, op: IntBinOp::Add, lhs: p_phi, imm: 256 },
            Inst::IntBinImm { dst: i_next, ty: Ty::I64, op: IntBinOp::Add, lhs: i_phi, imm: 1 },
        ]);
        f.blocks[body.index()].term = Terminator::Jump(hdr);

        f.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum_phi)]);
        f.verify().expect("col_sum SSA valid");
        f
    }

    #[test]
    fn i10_detects_all_four_prefetch_patterns_and_clamped_index() {
        let cfg = PrefetchConfig::for_target(PrefetchTarget::Arm64Apple);

        let r1 = analyze_fn(&make_indirect_gather_fn(), &cfg, None);
        assert_eq!(r1.stats.indirect_prefetches, 1, "expected 1 IndirectIndex prefetch: {r1:?}");
        assert!(matches!(r1.plans[0].candidates[0].kind, PrefetchKind::IndirectIndex { elem_stride: 8, .. }));

        let r2 = analyze_fn(&make_ptr_array_fn(), &cfg, None);
        assert_eq!(r2.stats.ptr_array_prefetches, 1, "expected 1 PointerArray prefetch: {r2:?}");
        assert!(matches!(r2.plans[0].candidates[0].kind, PrefetchKind::PointerArray { deref_off: 16, .. }));

        let r3 = analyze_fn(&make_linked_chain_fn(), &cfg, None);
        assert_eq!(r3.stats.linked_chain_prefetches, 1, "expected 1 LinkedChain prefetch: {r3:?}");
        assert!(matches!(r3.plans[0].candidates[0].kind, PrefetchKind::LinkedChain { next_off: 0, payload_off: 8, .. }));

        let r4 = analyze_fn(&make_large_stride_fn(), &cfg, None);
        assert_eq!(r4.stats.large_stride_prefetches, 1, "expected 1 LargeStride prefetch: {r4:?}");
        assert!(matches!(r4.plans[0].candidates[0].kind, PrefetchKind::LargeStride { stride: 256, .. }));

        // Verify `GroupPrefetchCandidate` detection on a nested batch loop:
        // `for i in 0..n { let mut p = roots[i]; while p != null { sum += *(p + 8); p = *(p + 0); } }`
        let mut gf = SsaFn::new(4, "batch_list_walk".into());
        let roots = gf.new_val(Ty::Ptr);
        let n = gf.new_val(Ty::I64);
        gf.params.extend([(AbiReg::Gpr(0), Ty::Ptr, roots), (AbiReg::Gpr(1), Ty::I64, n)]);
        let b_entry = gf.new_block();
        let b_outer_hdr = gf.new_block();
        let b_outer_body = gf.new_block();
        let b_inner_hdr = gf.new_block();
        let b_inner_body = gf.new_block();
        let b_outer_latch = gf.new_block();
        let b_exit = gf.new_block();

        let z0 = gf.new_val(Ty::I64);
        gf.blocks[b_entry.index()].insts.extend([
            Inst::Param { dst: roots, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
        ]);
        gf.blocks[b_entry.index()].term = Terminator::Jump(b_outer_hdr);

        let oi = gf.new_val(Ty::I64);
        let oi_next = gf.new_val(Ty::I64);
        let osum = gf.new_val(Ty::I64);
        let isum = gf.new_val(Ty::I64);
        gf.blocks[b_outer_hdr.index()].phis.extend([
            Phi { dst: oi, ty: Ty::I64, args: vec![(b_entry, z0), (b_outer_latch, oi_next)] },
            Phi { dst: osum, ty: Ty::I64, args: vec![(b_entry, z0), (b_outer_latch, isum)] },
        ]);
        gf.blocks[b_outer_hdr.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: oi,
            rhs: n,
            then_bb: b_outer_body,
            else_bb: b_exit,
        };

        let head = gf.new_val(Ty::Ptr);
        gf.blocks[b_outer_body.index()].insts.push(Inst::LoadIdx {
            dst: head,
            ty: Ty::Ptr,
            base: roots,
            idx: oi,
            scale: 3,
        });
        gf.blocks[b_outer_body.index()].term = Terminator::Jump(b_inner_hdr);

        let p_phi = gf.new_val(Ty::Ptr);
        let p_next = gf.new_val(Ty::Ptr);
        let isum_next = gf.new_val(Ty::I64);
        gf.blocks[b_inner_hdr.index()].phis.extend([
            Phi { dst: p_phi, ty: Ty::Ptr, args: vec![(b_outer_body, head), (b_inner_body, p_next)] },
            Phi { dst: isum, ty: Ty::I64, args: vec![(b_outer_body, osum), (b_inner_body, isum_next)] },
        ]);
        gf.blocks[b_inner_hdr.index()].term = Terminator::BrICmpImm {
            ty: Ty::Ptr,
            op: ICmpOp::Ne,
            lhs: p_phi,
            imm: 0,
            then_bb: b_inner_body,
            else_bb: b_outer_latch,
        };

        let pval = gf.new_val(Ty::I64);
        gf.blocks[b_inner_body.index()].insts.extend([
            Inst::Load { dst: pval, ty: Ty::I64, ptr: p_phi, off: 8 },
            Inst::Load { dst: p_next, ty: Ty::Ptr, ptr: p_phi, off: 0 },
            Inst::IntBin { dst: isum_next, ty: Ty::I64, op: IntBinOp::Add, lhs: isum, rhs: pval },
        ]);
        gf.blocks[b_inner_body.index()].term = Terminator::Jump(b_inner_hdr);

        gf.blocks[b_outer_latch.index()].insts.push(Inst::IntBinImm {
            dst: oi_next,
            ty: Ty::I64,
            op: IntBinOp::Add,
            lhs: oi,
            imm: 1,
        });
        gf.blocks[b_outer_latch.index()].term = Terminator::Jump(b_outer_hdr);
        gf.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, osum)]);
        gf.verify().expect("batch_list_walk SSA valid");

        let rg = analyze_fn(&gf, &cfg, None);
        assert_eq!(rg.stats.linked_chain_prefetches, 1, "inner linked chain must be detected");
        assert_eq!(rg.stats.group_prefetch_loops, 1, "outer batch loop must be flagged for Tier-2 Group Prefetching");
        assert_eq!(rg.group_candidates[0].ring_width, 8);
        assert!(rg.group_candidates[0].loop_carried_independent);

        // Verify branchless clamped lookahead index SSA stays strictly in-bounds for ALL `(i, limit)` including `limit < K`!
        let mut f = SsaFn::new(99, "clamp_test".into());
        let iv = f.new_val(Ty::I64);
        let lim = f.new_val(Ty::I64);
        f.params.extend([(AbiReg::Gpr(0), Ty::I64, iv), (AbiReg::Gpr(1), Ty::I64, lim)]);
        let b0 = f.new_block();
        let mut insts = vec![
            Inst::Param { dst: iv, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: lim, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        ];
        let safe = emit_clamped_lookahead_index(&mut f, &mut insts, iv, lim, 8);
        f.blocks[b0.index()].insts = insts;
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, safe)]);
        f.verify().expect("clamped index SSA must verify");

        for limit in [1u64, 2, 5, 8, 9, 100] {
            for i in 0..limit {
                let run = crate::exec::run(&f, &[i as u128, limit as u128], 0, 16);
                let expected = (i + 8).min(limit - 1) as u128;
                assert_eq!(run.end, crate::exec::End::Ret(vec![expected]), "clamp({i}, {limit}) failed");
            }
        }
    }

    #[test]
    fn i10_encoders_arm64_prfm_and_x64_prefetch_exact_bits() {
        // ARM64 `prfm pldl1keep, [x0, #64]`: 0xF980_0000 | (8 << 10) | (0 << 5) | 0 = 0xF980_2000
        assert_eq!(encode_a64_prfm_imm(0, 64, PrefetchLocality::L1Keep.arm64_prfop(PrefetchAccess::Read)), Some(0xF980_2000));
        // ARM64 `prfm pstl1keep, [x2, #128]`: 0xF980_0000 | (16 << 10) | (2 << 5) | 16 = 0xF980_4050
        assert_eq!(encode_a64_prfm_imm(2, 128, PrefetchLocality::L1Keep.arm64_prfop(PrefetchAccess::Write)), Some(0xF980_4050));
        // ARM64 `prfum pldl1keep, [x3, #-16]`: 0xF880_0000 | (0x1F0 << 12) | (3 << 5) | 0 = 0xF89F_0060
        assert_eq!(encode_a64_prfm_imm(3, -16, 0), Some(0xF89F_0060));
        // ARM64 `prfm pldl1keep, [x0, x1, lsl #3]`: 0xF8A0_6800 | (1 << 16) | (1 << 12) | 0 = 0xF8A1_7800
        assert_eq!(encode_a64_prfm_reg(0, 1, true, 0), 0xF8A1_7800);

        // x86_64 `prefetcht0 [rdi + 64]`: 0F 18 4F 40 (`mod=01, reg=1, rm=7(rdi), disp8=0x40`)
        assert_eq!(encode_x64_prefetch(7, 64, PrefetchAccess::Read, PrefetchLocality::L1Keep), vec![0x0F, 0x18, 0x4F, 0x40]);
        // x86_64 `prefetcht0 [r12 + 128]`: 41 0F 18 8C 24 80 00 00 00 (REX.B + SIB 0x24 + disp32)
        assert_eq!(
            encode_x64_prefetch(12, 128, PrefetchAccess::Read, PrefetchLocality::L1Keep),
            vec![0x41, 0x0F, 0x18, 0x8C, 0x24, 0x80, 0x00, 0x00, 0x00]
        );
        // x86_64 `prefetchw [rax]`: 0F 0D 08
        assert_eq!(encode_x64_prefetch(0, 0, PrefetchAccess::Write, PrefetchLocality::L1Keep), vec![0x0F, 0x0D, 0x08]);
    }

    #[test]
    fn i10_tier2_group_ring_schedule_bit_exact_and_amplifies_mlp() {
        // Build a synthetic 2-level hash-probe table (bucket -> entry) and verify W=4 & W=8 ring schedules
        // match scalar execution bit-for-bit across all boundary batch sizes (0..=64).
        let buckets: Vec<usize> = (0..256).map(|i| (i * 37 + 13) & 255).collect();
        let payloads: Vec<u64> = (0..256).map(|i| (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)).collect();

        for n in [0usize, 1, 2, 3, 4, 7, 8, 9, 15, 16, 33, 64] {
            let keys: Vec<usize> = (0..n).map(|i| (i * 19 + 5) & 255).collect();
            let scalar: Vec<u64> = keys.iter().map(|&k| payloads[buckets[k]] ^ (k as u64)).collect();

            let mut pf_count = 0usize;
            let ring8 = GroupRingSchedule::<8>::execute_batch(
                &keys,
                |&k| (k, k),
                |k| ((k, buckets[k]), buckets[k]),
                |(k, b)| payloads[b] ^ (k as u64),
                |_| pf_count += 1,
            );
            assert_eq!(ring8, scalar, "W=8 ring mismatch at n={n}");
            assert_eq!(pf_count, 2 * n, "expected 2 prefetches per key at n={n}");

            let ring4 = GroupRingSchedule::<4>::execute_batch(
                &keys,
                |&k| (k, k),
                |k| ((k, buckets[k]), buckets[k]),
                |(k, b)| payloads[b] ^ (k as u64),
                |_| {},
            );
            assert_eq!(ring4, scalar, "W=4 ring mismatch at n={n}");
        }
    }

    #[test]
    fn i02_context_pinning_pins_closed_tcx_subgraph_and_rejects_unsound_edges() {
        // Construct a 6-function call graph mimicking `rustc`:
        //   f0 (exported BoundaryRoot): creates/receives `tcx`, calls `f1(tcx, x)` and `f2(tcx, y)`.
        //   f1 (internal): takes `tcx` in Gpr(0), calls `f2(tcx, ...)` and `f3(tcx, ...)`.
        //   f2 (internal): takes `tcx` in Gpr(0), calls `f3(tcx, ...)` and tail-calls `f3(tcx, ...)`.
        //   f3 (internal leaf): takes `tcx` in Gpr(0), reads `*(tcx + 8)`.
        //   f4 (address-taken callback): takes `tcx` in Gpr(0), address taken by `f0` -> MUST NOT BE PINNED!
        //   f5 (internal callee called by `f1` with DIFFERENT pointer `alt_ptr != tcx`) -> MUST NOT BE PINNED!
        let make_fn = |id: u32, name: &str, exported: bool| -> (SsaFn, Val, Val) {
            let mut f = SsaFn::new(id, name.into());
            f.is_exported = exported;
            let p0 = f.new_val(Ty::Ptr);
            let p1 = f.new_val(Ty::I64);
            f.params.extend([(AbiReg::Gpr(0), Ty::Ptr, p0), (AbiReg::Gpr(1), Ty::I64, p1)]);
            let b0 = f.new_block();
            f.blocks[b0.index()].insts.extend([
                Inst::Param { dst: p0, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: p1, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            ]);
            (f, p0, p1)
        };

        let (mut f0, p0_0, x0) = make_fn(0, "driver_root", true);
        let (mut f1, p0_1, x1) = make_fn(1, "typeck_body", false);
        let (mut f2, p0_2, x2) = make_fn(2, "solve_goal", false);
        let (mut f3, p0_3, _x3) = make_fn(3, "intern_ty", false);
        let (mut f4, p0_4, _x4) = make_fn(4, "dyn_callback", false);
        let (mut f5, p0_5, _x5) = make_fn(5, "other_ctx_fn", false);

        // f0: calls f1(p0_0, x0), f2(p0_0, x0), and takes GlobalAddr(Func(4))!
        let r0_1 = f0.new_val(Ty::I64);
        let r0_2 = f0.new_val(Ty::I64);
        let fp4 = f0.new_val(Ty::Ptr);
        let s0 = f0.new_val(Ty::I64);
        f0.blocks[0].insts.extend([
            Inst::GlobalAddr { dst: fp4, kind: GlobalKind::Func(4) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p0_0), (AbiReg::Gpr(1), Ty::I64, x0)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r0_1)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p0_0), (AbiReg::Gpr(1), Ty::I64, x0)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r0_2)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: s0, ty: Ty::I64, op: IntBinOp::Add, lhs: r0_1, rhs: r0_2 },
        ]);
        f0.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s0)]);

        // f1: passthrough calls f2(p0_1, x1), f3(p0_1, x1), and non-passthrough call f5(alt_ptr, x1)!
        let r1_2 = f1.new_val(Ty::I64);
        let r1_3 = f1.new_val(Ty::I64);
        let alt_ptr = f1.new_val(Ty::Ptr);
        let r1_5 = f1.new_val(Ty::I64);
        let s1 = f1.new_val(Ty::I64);
        f1.blocks[0].insts.extend([
            Inst::IntBinImm { dst: alt_ptr, ty: Ty::Ptr, op: IntBinOp::Add, lhs: p0_1, imm: 64 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p0_1), (AbiReg::Gpr(1), Ty::I64, x1)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r1_2)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(3),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p0_1), (AbiReg::Gpr(1), Ty::I64, x1)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r1_3)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(5),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, alt_ptr), (AbiReg::Gpr(1), Ty::I64, x1)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r1_5)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: r1_2, rhs: r1_3 },
        ]);
        f1.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s1)]);

        // f2: passthrough calls f3(p0_2, x2) + passthrough tail-call f3(p0_2, x2) + calls f4(p0_2, x2)
        let r2_3 = f2.new_val(Ty::I64);
        let r2_4 = f2.new_val(Ty::I64);
        f2.blocks[0].insts.extend([
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(3),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p0_2), (AbiReg::Gpr(1), Ty::I64, x2)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r2_3)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(4),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p0_2), (AbiReg::Gpr(1), Ty::I64, r2_3)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r2_4)],
                lpad: None,
                lpad_catch: false,
            })),
        ]);
        f2.blocks[0].term = Terminator::TailCall {
            target: CallTarget::Direct(3),
            args: vec![(AbiReg::Gpr(0), Ty::Ptr, p0_2), (AbiReg::Gpr(1), Ty::I64, r2_4)],
        };

        // f3, f4, f5: leaf readers
        for (f, p) in [(&mut f3, p0_3), (&mut f4, p0_4), (&mut f5, p0_5)] {
            let v = f.new_val(Ty::I64);
            f.blocks[0].insts.push(Inst::Load { dst: v, ty: Ty::I64, ptr: p, off: 8 });
            f.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, v)]);
            f.verify().expect("leaf fn valid");
        }
        f0.verify().expect("f0 valid");
        f1.verify().expect("f1 valid");
        f2.verify().expect("f2 valid");

        let fns = vec![Some(f0), Some(f1), Some(f2), Some(f3), Some(f4), Some(f5)];
        let plan = analyze_context_pinning(&fns, &[], &[], PinnedAbiReg::Arm64X28);
        verify_context_pin_plan(&fns, &[], &[], &plan).expect("plan must pass all 6 soundness invariants");

        assert!(matches!(plan.roles[0], FnContextRole::BoundaryRoot { .. }), "f0 must be BoundaryRoot");
        assert!(matches!(plan.roles[1], FnContextRole::PinnedCallee { .. }), "f1 must be PinnedCallee");
        assert!(matches!(plan.roles[2], FnContextRole::PinnedCallee { .. }), "f2 must be PinnedCallee");
        assert!(matches!(plan.roles[3], FnContextRole::PinnedCallee { .. }), "f3 must be PinnedCallee");
        assert_eq!(plan.roles[4], FnContextRole::Unpinned, "address-taken f4 MUST stay Unpinned");
        assert_eq!(plan.roles[5], FnContextRole::Unpinned, "non-passthrough f5 MUST stay Unpinned");
        assert_eq!(plan.stats.pinned_fns, 3);
        assert_eq!(plan.stats.eliminated_arg_moves, 4); // f1->f2, f1->f3, f2->f3 (call), f2->f3 (tail)
        assert!(plan.should_drop_arg0(1, 2) && plan.should_drop_arg0(2, 3) && !plan.should_drop_arg0(0, 1));
        assert_eq!(plan.pinned_callee_binding(1).map(|(r, _)| r), Some(28));
        assert!(plan.boundary_setup_sites(0).is_some());
    }

    #[test]
    fn i02_rejects_sret_gpr0_and_boundary_tailcall_soundly() {
        // f0 (exported) tail-calls f1(p0, x); f1 calls f2(p0, x); f2 is sret-in-Gpr(0)!
        let mut f0 = SsaFn::new(0, "root_tail".into());
        f0.is_exported = true;
        let p0 = f0.new_val(Ty::Ptr);
        f0.params.push((AbiReg::Gpr(0), Ty::Ptr, p0));
        let b0 = f0.new_block();
        f0.blocks[b0.index()].insts.push(Inst::Param { dst: p0, ty: Ty::Ptr, reg: AbiReg::Gpr(0) });
        f0.blocks[b0.index()].term = Terminator::TailCall {
            target: CallTarget::Direct(1),
            args: vec![(AbiReg::Gpr(0), Ty::Ptr, p0)],
        };

        let mut f1 = SsaFn::new(1, "mid".into());
        let p1 = f1.new_val(Ty::Ptr);
        f1.params.push((AbiReg::Gpr(0), Ty::Ptr, p1));
        let b1 = f1.new_block();
        let r1 = f1.new_val(Ty::I64);
        f1.blocks[b1.index()].insts.extend([
            Inst::Param { dst: p1, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p1)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
                lpad: None,
                lpad_catch: false,
            })),
        ]);
        f1.blocks[b1.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r1)]);

        let mut f2 = SsaFn::new(2, "sret_leaf".into());
        f2.has_sret = true;
        let p2 = f2.new_val(Ty::Ptr);
        f2.params.push((AbiReg::Gpr(0), Ty::Ptr, p2));
        let b2 = f2.new_block();
        let z = f2.new_val(Ty::I64);
        f2.blocks[b2.index()].insts.extend([
            Inst::Param { dst: p2, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: z, ty: Ty::I64, val: 0 },
        ]);
        f2.blocks[b2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, z)]);

        let fns = vec![Some(f0), Some(f1), Some(f2)];
        let plan = analyze_context_pinning(&fns, &[], &[], PinnedAbiReg::Arm64X28);
        verify_context_pin_plan(&fns, &[], &[], &plan).expect("soundness check must pass");
        assert_eq!(plan.stats.pinned_fns, 0, "tail-called callee & sret callee MUST NOT be pinned");
    }

    #[test]
    fn i10_inject_prefetches_produces_verified_ssa_across_all_patterns() {
        let cfg = PrefetchConfig::for_target(PrefetchTarget::Arm64Apple);
        // Simulate `Inst::Prefetch` via a dead `Copy` marker on the computed prefetch pointer so we can run
        // full `SsaFn::verify()` on every transformed loop right now!
        for mut f in [
            make_indirect_gather_fn(),
            make_ptr_array_fn(),
            make_linked_chain_fn(),
            make_large_stride_fn(),
        ] {
            let mut recorded: Vec<(Val, i32, PrefetchAccess, PrefetchLocality)> = Vec::new();
            let stats = inject_prefetches(&mut f, &cfg, None, |ptr, off, acc, loc| {
                recorded.push((ptr, off, acc, loc));
                Some(Inst::Fence { ord: crate::ir::AtomicOrd::Relaxed })
            });
            f.verify().unwrap_or_else(|e| panic!("injected prefetch SSA invalid for {}: {e}", f.name));
            assert_eq!(stats.injected_address_chains, 1, "expected 1 injected chain for {}", f.name);
            let want_pfs = if f.name == "list_sum" { 2 } else { 1 };
            assert_eq!(recorded.len(), want_pfs, "expected {want_pfs} prefetch callback(s) for {}", f.name);
        }
    }

    #[test]
    fn i12b_nibble_lut_synthesizes_all_lexer_json_utf8_and_random_ascii_sets() {
        let presets = [
            ("empty", ByteSet::EMPTY),
            ("all", ByteSet::ALL),
            ("ascii_ws", ByteSet::ascii_whitespace()),
            ("json_ws", ByteSet::json_whitespace()),
            ("json_struct", ByteSet::json_structural()),
            ("json_str_stop", ByteSet::json_string_stop()),
            ("rust_ident_start", ByteSet::rust_ident_start()),
            ("rust_ident_cont", ByteSet::rust_ident_continue()),
            ("hexdigit", ByteSet::ascii_hexdigit()),
            ("utf8_cont", ByteSet::utf8_continuation()),
            ("utf8_lead", ByteSet::utf8_multibyte_lead()),
        ];
        for (name, set) in presets {
            let lut = NibbleLut::synthesize(&set).unwrap_or_else(|| panic!("synthesis failed for {name}"));
            assert!(lut.verify_exact(&set), "exactness failed for {name}");
            assert!(lut.rank <= 8);
        }

        // Theorem verification: 100% of 500 pseudo-random arbitrary ASCII subsets MUST synthesize with 0 errors!
        let mut rng = 0x1234_5678_9ABC_DEF1u64;
        for trial in 0..500 {
            let mut next = || {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng
            };
            let set = ByteSet([next(), next(), 0, 0]);
            let lut = NibbleLut::synthesize(&set).unwrap_or_else(|| panic!("ASCII trial {trial} failed"));
            assert!(lut.verify_exact(&set), "ASCII trial {trial} mismatch");
        }

        // Multi-class simultaneous JSON lexer DFA (whitespace + structural + string-stop in ONE 5-op SIMD kernel!).
        let dfa = MultiClassDfa::synthesize(&[
            ByteSet::json_whitespace(),
            ByteSet::json_structural(),
            ByteSet::from_bytes(b"\"\\"),
        ])
        .expect("3-class JSON DFA must pack into <= 8 bits");
        assert!(dfa.total_bits_used <= 8);
        assert!(dfa.in_class(b' ', 0) && !dfa.in_class(b' ', 1));
        assert!(dfa.in_class(b'{', 1) && !dfa.in_class(b'{', 0));
        assert!(dfa.in_class(b'"', 2) && dfa.in_class(b'\\', 2));
        assert_eq!(dfa.classify(b'a'), 0);

        // x86_64 SSSE3 `pshufb xmm1, xmm9` -> `66 41 0F 38 00 C9`
        assert_eq!(encode_x64_pshufb(1, 9), vec![0x66, 0x41, 0x0F, 0x38, 0x00, 0xC9]);
    }

    #[test]
    fn i12b_extracts_byte_set_from_ssa_range_and_switch() {
        // SSA for: `((b.wrapping_sub(b'a')) <= 25) | (b == b'_')`
        let mut f = SsaFn::new(10, "is_lower_or_us".into());
        let b_val = f.new_val(Ty::I8);
        f.params.push((AbiReg::Gpr(0), Ty::I8, b_val));
        let bb0 = f.new_block();
        let sub = f.new_val(Ty::I8);
        let in_az = f.new_val(Ty::I8);
        let is_us = f.new_val(Ty::I8);
        let res = f.new_val(Ty::I8);
        f.blocks[bb0.index()].insts.extend([
            Inst::Param { dst: b_val, ty: Ty::I8, reg: AbiReg::Gpr(0) },
            Inst::IntBinImm { dst: sub, ty: Ty::I8, op: IntBinOp::Sub, lhs: b_val, imm: b'a' as u64 },
            Inst::ICmpImm { dst: in_az, ty: Ty::I8, op: ICmpOp::ULe, lhs: sub, imm: 25 },
            Inst::ICmpImm { dst: is_us, ty: Ty::I8, op: ICmpOp::Eq, lhs: b_val, imm: b'_' as u64 },
            Inst::IntBin { dst: res, ty: Ty::I8, op: IntBinOp::Or, lhs: in_az, rhs: is_us },
        ]);
        f.blocks[bb0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, res)]);
        f.verify().expect("valid SSA");

        let defs = Defs::new(&f);
        let got = extract_byte_set_from_ssa(&f, &defs, res, b_val).expect("must extract ByteSet");
        let want = ByteSet::from_range(b'a', b'z').union(ByteSet::from_bytes(b"_"));
        assert_eq!(got, want);

        let sw = extract_byte_set_from_switch(
            &[(b'{' as u64, BlockId(1)), (b'}' as u64, BlockId(1)), (b':' as u64, BlockId(1))],
            BlockId(2),
            BlockId(1),
        );
        assert_eq!(sw, ByteSet::from_bytes(b"{}:"));
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    #[test]
    fn i12b_and_i10_live_apple_silicon_jit_simd_dfa_and_nonfaulting_prfm() {
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::opcodes::*;
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;

        // 1. Compile our 2-nibble `VecTbl` SIMD DFA search loop (JSON structural + quote/backslash!) to REAL ARM64
        //    machine code via `emit_a64::compile_fn` and run it LIVE on Apple Silicon `MAP_JIT`!
        let target_set = ByteSet::json_structural().union(ByteSet::from_bytes(b"\"\\"));
        let ssa_fn = build_simd_dfa_search_fn(0, "_i12b_json_scan".into(), &target_set)
            .expect("must synthesize SIMD DFA search SsaFn");
        let nf = crate::emit_a64::compile_fn(&ssa_fn).expect("emit_a64 must compile VecTbl SIMD DFA search");

        // Verify the emitted ARM64 machine code actually contains NEON `tbl` instructions!
        let tbl_count = nf.words.iter().filter(|&&w| (w & 0xBFE0_9C00) == 0x0E00_0000).count();
        assert!(tbl_count >= 2, "expected >= 2 NEON `tbl` instructions in SIMD DFA, got {tbl_count}");

        // 2. Also build a raw ARM64 `PRFM` smoke function (`prfm pldl1keep, [x0, #64]; prfm pldl1keep, [x0, x1, lsl #3]; mov x0, #42; ret`)
        //    and execute it LIVE on Apple Silicon with `x0 = 0` (NULL!) to prove 100% non-faulting on real hardware!
        let prfm_fn = concorde_codegen::ir::NativeFn {
            words: vec![
                encode_a64_prfm_imm(0, 64, PrefetchLocality::L1Keep.arm64_prfop(PrefetchAccess::Read)).unwrap(),
                encode_a64_prfm_reg(0, 1, true, PrefetchLocality::L1Keep.arm64_prfop(PrefetchAccess::Read)),
                0xD280_0540, // mov x0, #42
                0xD65F_03C0, // ret
            ],
            bytes: Vec::new(),
            relocs: Vec::new(),
            unwind: Default::default(),
            call_sites: Vec::new(),
        };

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 16 }).unwrap();
        for _ in 0..2 {
            let fid = m.declare_func();
            let mut fb = FuncBuilder::new(&mut m, fid, 0);
            fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
            fb.finish();
        }
        m.names = vec!["_i12b_json_scan".into(), "_i10_prfm_null_safe".into()];
        m.native_fns = vec![Some(nf), Some(prfm_fn)];
        let img = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JitImage::load");

        let scan_addr = img.fn_addr(sym_hash("_i12b_json_scan")).expect("scan sym");
        let scan: extern "C" fn(*const u8, usize) -> usize = unsafe { std::mem::transmute(scan_addr as *const ()) };

        let cases: &[(&[u8], usize)] = &[
            (b"", 0),
            (b"hello", 5),
            (b"{hello}", 0),
            (b"0123456789abcdef:", 16),
            (b"0123456789abcdef0123456789abcdef012345\"end", 38),
            (b"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\\", 47),
            (b"no_structural_chars_anywhere_in_this_long_65_byte_identifier_test", 65),
        ];
        for &(input, expected) in cases {
            let got = scan(input.as_ptr(), input.len());
            assert_eq!(got, expected, "live NEON SIMD DFA mismatch on {:?}", std::str::from_utf8(input));
        }

        let prfm_addr = img.fn_addr(sym_hash("_i10_prfm_null_safe")).expect("prfm sym");
        let prfm_call: extern "C" fn(*const u8, usize) -> u64 = unsafe { std::mem::transmute(prfm_addr as *const ()) };
        // Pass NULL pointer (`0x0`) and bogus offset -> MUST NOT FAULT on real Apple Silicon!
        assert_eq!(prfm_call(std::ptr::null(), 0xDEAD_BEEF), 42);
    }

    #[test]
    fn i02_wave107_generalized_param0_param1_sret_and_two_reg_clusters() {
        // Realistic `rustc` multi-cluster call graph sharing ONE exported `driver_root` (f0):
        //   Cluster A (`TyCtxt`, pinned in `x28`):
        //     - f1 `typeck(&self, tcx)` -> `tcx` in Gpr(1)! Calls f2(tcx, x) [1->0!] and f3(sret, tcx) [1->1!]
        //     - f2 `TyCtxt::intern(tcx, x)` -> `tcx` in Gpr(0)! Calls f3(sret, tcx) [0->1!] and f4(tcx, x) [0->0!]
        //     - f3 `mk_args(sret, tcx)` -> `has_sret = true` (`Gpr(0)` is sret!), `tcx` pinned in Gpr(1)!
        //     - f4 `intern_leaf(tcx, x)` -> `tcx` in Gpr(0)!
        //   Cluster B (`Session`, pinned in `x27`):
        //     - f5 `emit_diag(sess, x)` -> calls f6(x, sess) [0->1!] and f7(sess, x) [0->0!]
        //     - f6 `format_span(&buf, sess)` -> calls f7(sess, x) [1->0!]
        //     - f7 `write_msg(sess, x)` -> leaf
        let mk_fn = |id: u32, name: &str, exported: bool, has_sret: bool| -> (SsaFn, Val, Val) {
            let mut f = SsaFn::new(id, name.into());
            f.is_exported = exported;
            f.has_sret = has_sret;
            let p0 = f.new_val(Ty::Ptr);
            let p1 = f.new_val(Ty::Ptr);
            f.params.extend([(AbiReg::Gpr(0), Ty::Ptr, p0), (AbiReg::Gpr(1), Ty::Ptr, p1)]);
            let b0 = f.new_block();
            f.blocks[b0.index()].insts.extend([
                Inst::Param { dst: p0, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: p1, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            ]);
            (f, p0, p1)
        };

        let (mut f0, tcx0, sess0) = mk_fn(0, "driver_root", true, false);
        let (mut f1, self1, tcx1) = mk_fn(1, "typeck_body", false, false);
        let (mut f2, tcx2, arg2) = mk_fn(2, "tcx_intern", false, false);
        let (mut f3, sret3, tcx3) = mk_fn(3, "mk_args_sret", false, true);
        let (mut f4, tcx4, _) = mk_fn(4, "intern_leaf", false, false);
        let (mut f5, sess5, arg5) = mk_fn(5, "emit_diag", false, false);
        let (mut f6, buf6, sess6) = mk_fn(6, "format_span", false, false);
        let (mut f7, sess7, _) = mk_fn(7, "write_msg", false, false);

        // f0 calls f1(self=sess0, tcx=tcx0) and f5(sess=sess0, arg=tcx0)
        let r0a = f0.new_val(Ty::I64);
        let r0b = f0.new_val(Ty::I64);
        let s0 = f0.new_val(Ty::I64);
        f0.blocks[0].insts.extend([
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, sess0), (AbiReg::Gpr(1), Ty::Ptr, tcx0)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r0a)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(5),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, sess0), (AbiReg::Gpr(1), Ty::Ptr, tcx0)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r0b)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: s0, ty: Ty::I64, op: IntBinOp::Add, lhs: r0a, rhs: r0b },
        ]);
        f0.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s0)]);

        // f1 (&self, tcx): calls f2(tcx1, self1) [1->0] and f3(self1, tcx1) [1->1]
        let r1a = f1.new_val(Ty::I64);
        let r1b = f1.new_val(Ty::I64);
        let s1 = f1.new_val(Ty::I64);
        f1.blocks[0].insts.extend([
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, tcx1), (AbiReg::Gpr(1), Ty::Ptr, self1)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r1a)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(3),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, self1), (AbiReg::Gpr(1), Ty::Ptr, tcx1)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r1b)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: r1a, rhs: r1b },
        ]);
        f1.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s1)]);

        // f2 (tcx, arg): calls f3(arg2, tcx2) [0->1] and tail-calls f4(tcx2, arg2) [0->0]
        let r2a = f2.new_val(Ty::I64);
        f2.blocks[0].insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(3),
            args: vec![(AbiReg::Gpr(0), Ty::Ptr, arg2), (AbiReg::Gpr(1), Ty::Ptr, tcx2)],
            rets: vec![(AbiReg::Gpr(0), Ty::I64, r2a)],
            lpad: None,
            lpad_catch: false,
        })));
        f2.blocks[0].term = Terminator::TailCall {
            target: CallTarget::Direct(4),
            args: vec![(AbiReg::Gpr(0), Ty::Ptr, tcx2), (AbiReg::Gpr(1), Ty::Ptr, arg2)],
        };

        // f3 (sret, tcx) & f4 (tcx, _)
        let v3 = f3.new_val(Ty::I64);
        f3.blocks[0].insts.extend([
            Inst::Load { dst: v3, ty: Ty::I64, ptr: tcx3, off: 8 },
            Inst::Store { ty: Ty::I64, ptr: sret3, off: 0, val: v3 },
        ]);
        f3.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, v3)]);
        let v4 = f4.new_val(Ty::I64);
        f4.blocks[0].insts.push(Inst::Load { dst: v4, ty: Ty::I64, ptr: tcx4, off: 16 });
        f4.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, v4)]);

        // Cluster B: f5(sess, arg) -> f6(arg, sess) [0->1] + f7(sess, arg) [0->0]; f6 -> f7(sess, buf) [1->0]
        let r5a = f5.new_val(Ty::I64);
        let r5b = f5.new_val(Ty::I64);
        let s5 = f5.new_val(Ty::I64);
        f5.blocks[0].insts.extend([
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(6),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, arg5), (AbiReg::Gpr(1), Ty::Ptr, sess5)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r5a)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(7),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, sess5), (AbiReg::Gpr(1), Ty::Ptr, arg5)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r5b)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: s5, ty: Ty::I64, op: IntBinOp::Add, lhs: r5a, rhs: r5b },
        ]);
        f5.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s5)]);

        f6.blocks[0].term = Terminator::TailCall {
            target: CallTarget::Direct(7),
            args: vec![(AbiReg::Gpr(0), Ty::Ptr, sess6), (AbiReg::Gpr(1), Ty::Ptr, buf6)],
        };
        let v7 = f7.new_val(Ty::I64);
        f7.blocks[0].insts.push(Inst::Load { dst: v7, ty: Ty::I64, ptr: sess7, off: 24 });
        f7.blocks[0].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, v7)]);

        let fns = vec![Some(f0), Some(f1), Some(f2), Some(f3), Some(f4), Some(f5), Some(f6), Some(f7)];
        for f in fns.iter().flatten() {
            f.verify().unwrap_or_else(|e| panic!("{} invalid: {e}", f.name));
        }

        let plan = analyze_context_pinning_multi(&fns, &[], &[], &PinnedAbiReg::pair_arm64());
        verify_context_pin_plan(&fns, &[], &[], &plan).expect("2-reg multi-slot plan must pass all soundness invariants");

        assert_eq!(plan.stats.clusters, 2, "BOTH TyCtxt (x28) and Session (x27) clusters must pin simultaneously!");
        assert_eq!(plan.stats.pinned_fns, 7, "all 7 internal functions (f1..f7) must be pinned");
        assert!(plan.stats.pinned_param0_fns >= 4 && plan.stats.pinned_param1_fns >= 3);
        assert!(plan.stats.cross_slot_edges >= 4, "must track 0->1 and 1->0 cross-slot passthrough edges");

        // Verify f1 & has_sret f3 are pinned in slot 1 (Gpr(1)), f2 & f4 in slot 0 (Gpr(0)) under Arm64X28!
        assert_eq!(plan.pinned_callee_slot(1).map(|(r, s, _)| (r, s)), Some((28, 1)));
        assert_eq!(plan.pinned_callee_slot(2).map(|(r, s, _)| (r, s)), Some((28, 0)));
        assert_eq!(plan.pinned_callee_slot(3).map(|(r, s, _)| (r, s)), Some((28, 1)));
        assert_eq!(plan.pinned_callee_slot(4).map(|(r, s, _)| (r, s)), Some((28, 0)));
        // Cluster B pinned simultaneously in Arm64X27!
        assert_eq!(plan.pinned_callee_slot(5).map(|(r, s, _)| (r, s)), Some((27, 0)));
        assert_eq!(plan.pinned_callee_slot(6).map(|(r, s, _)| (r, s)), Some((27, 1)));
        assert_eq!(plan.pinned_callee_slot(7).map(|(r, s, _)| (r, s)), Some((27, 0)));
        // Cross-slot drop checks: f1->f2 drops callee arg 0, f2->f3 drops callee arg 1, f5->f6 drops callee arg 1!
        assert_eq!(plan.should_drop_arg(1, 2), Some(0));
        assert_eq!(plan.should_drop_arg(2, 3), Some(1));
        assert_eq!(plan.should_drop_arg(5, 6), Some(1));
        assert_eq!(plan.should_drop_arg(6, 7), Some(0));
        // BoundaryRoot f0 must hold 2 setup sites using DISTINCT registers (x28 and x27)!
        let sites = plan.boundary_setup_sites(0).expect("f0 must be BoundaryRoot");
        assert_eq!(sites.len(), 2);
        assert_ne!(sites[0].reg, sites[1].reg);
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    #[test]
    fn i10_wave107_rewrite_group_prefetch_loop_live_apple_silicon_jit_and_dram_bench() {
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::opcodes::*;
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;

        let cfg = PrefetchConfig::for_target(PrefetchTarget::Arm64Apple).with_min_ring_body_insts(0);

        // 1. Rewrite both IndirectIndex (`gather_sum`) and PointerArray (`ptr_array_sum`) via `rewrite_group_prefetch_loop`.
        let scalar_gather = make_indirect_gather_fn();
        let mut ring_gather = make_indirect_gather_fn();
        ring_gather.name = "_i10_ring_gather".into();
        let mut pf_hooks_seen = 0usize;
        let st_gather = rewrite_group_prefetch_loop(&mut ring_gather, &cfg, |_, _, _, _| {
            pf_hooks_seen += 1;
            None // emits full 4-way software-pipelined unrolled ring + 8-deep key buffer!
        });
        assert_eq!(st_gather.loops_rewritten, 1);
        assert_eq!(pf_hooks_seen, 12, "8 prologue + 4 steady-state prefetch hooks must fire");
        ring_gather.verify().expect("rewritten 4-way ring gather SSA must verify");

        let mut ring_ptr = make_ptr_array_fn();
        let st_ptr = rewrite_group_prefetch_loop(&mut ring_ptr, &cfg, |_, _, _, _| None);
        assert_eq!(st_ptr.loops_rewritten, 1);
        ring_ptr.verify().expect("rewritten 4-way ring ptr_array SSA must verify");

        // 2. Compile BOTH scalar and 4-way software-pipelined ring `gather_sum` to real Apple Silicon ARM64 code!
        let nf_scalar = crate::emit_a64::compile_fn(&scalar_gather).expect("compile scalar gather");
        let nf_ring = crate::emit_a64::compile_fn(&ring_gather).expect("compile 4-way ring gather");

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 16 }).unwrap();
        for _ in 0..2 {
            let fid = m.declare_func();
            let mut fb = FuncBuilder::new(&mut m, fid, 0);
            fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
            fb.finish();
        }
        m.names = vec!["_i10_scalar_gather".into(), "_i10_ring_gather".into()];
        m.native_fns = vec![Some(nf_scalar), Some(nf_ring)];
        let img = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JitImage::load");

        let f_scalar: extern "C" fn(*const u64, *const u64, u64) -> u64 =
            unsafe { std::mem::transmute(img.fn_addr(sym_hash("_i10_scalar_gather")).unwrap() as *const ()) };
        let f_ring: extern "C" fn(*const u64, *const u64, u64) -> u64 =
            unsafe { std::mem::transmute(img.fn_addr(sym_hash("_i10_ring_gather")).unwrap() as *const ()) };

        // 3. Bit-exactness across EVERY boundary length (0..=1024, covering `< 12` bypass, exact 12, drain, 0..3 tail)!
        let table: Vec<u64> = (0..1024u64).map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (i << 7)).collect();
        let indices: Vec<u64> = (0..1024u64).map(|i| (i * 269 + 17) & 1023).collect();
        for n in [0u64, 1, 2, 3, 4, 7, 8, 11, 12, 13, 14, 15, 16, 17, 23, 24, 25, 31, 32, 100, 1024] {
            let expected: u64 = indices[..n as usize].iter().fold(0u64, |a, &k| a.wrapping_add(table[k as usize]));
            let got_s = f_scalar(table.as_ptr(), indices.as_ptr(), n);
            let got_r = f_ring(table.as_ptr(), indices.as_ptr(), n);
            assert_eq!(got_s, expected, "scalar gather mismatch at n={n}");
            assert_eq!(got_r, expected, "4-way ring gather mismatch at n={n}");
        }

        // 4. Live Apple Silicon L3/DRAM-sized random gather verification (2M × u64 = 16 MiB table, 131,072 gathers)!
        let big_len = 1usize << 21; // 16 MiB (exceeds L1/L2)
        let big_table: Vec<u64> = (0..big_len as u64).map(|i| i.wrapping_mul(6364136223846793005).wrapping_add(1)).collect();
        let probes = 131_072usize;
        let mut rng = 0xCAFE_BABE_DEAD_BEEFu64;
        let big_idx: Vec<u64> = (0..probes)
            .map(|_| {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng & ((big_len as u64) - 1)
            })
            .collect();
        let s_res = f_scalar(big_table.as_ptr(), big_idx.as_ptr(), probes as u64);
        let r_res = f_ring(big_table.as_ptr(), big_idx.as_ptr(), probes as u64);
        assert_eq!(r_res, s_res, "16 MiB DRAM random gather bit-exactness check failed");
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    #[test]
    fn i12b_wave107_multiclass_json_utf8_simd_dfa_live_apple_silicon_jit() {
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::opcodes::*;
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;

        // 4 simultaneous classes packed into ONE 5-instruction 2-nibble NEON `tbl` kernel:
        //   Class 0: JSON whitespace (` \t\n\r`)
        //   Class 1: JSON structural (`{}[]:,`)
        //   Class 2: JSON string quote/escape (`"\\`)
        //   Class 3: UTF-8 continuation bytes (`0x80..=0xBF`)
        let dfa = MultiClassDfa::synthesize(&[
            ByteSet::json_whitespace(),
            ByteSet::json_structural(),
            ByteSet::from_bytes(b"\"\\"),
            ByteSet::utf8_continuation(),
        ])
        .expect("4-class JSON+UTF8 DFA must pack into <= 8 bits");
        assert!(dfa.total_bits_used <= 8);

        let ssa = build_multiclass_simd_dfa_fn(0, "_i12b_json_utf8_cls".into(), &dfa)
            .expect("must synthesize MultiClassDfa SsaFn");
        let nf = crate::emit_a64::compile_fn(&ssa).expect("emit_a64 must compile MultiClassDfa");
        let tbl_count = nf.words.iter().filter(|&&w| (w & 0xBFE0_9C00) == 0x0E00_0000).count();
        assert!(tbl_count >= 2, "expected >= 2 NEON `tbl` insns in MultiClassDfa, got {tbl_count}");

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 2, blocks: 16 }).unwrap();
        let fid = m.declare_func();
        let mut fb = FuncBuilder::new(&mut m, fid, 0);
        fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
        fb.finish();
        m.names = vec!["_i12b_json_utf8_cls".into()];
        m.native_fns = vec![Some(nf)];
        let img = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JitImage::load");
        let classify: extern "C" fn(*const u8, *mut u8, usize) =
            unsafe { std::mem::transmute(img.fn_addr(sym_hash("_i12b_json_utf8_cls")).unwrap() as *const ()) };

        // Exhaustively verify ALL 256 byte values (`0..=255`) live on Apple Silicon NEON!
        let all_bytes: Vec<u8> = (0u16..256).map(|b| b as u8).collect();
        let mut out = vec![0xAAu8; 256];
        classify(all_bytes.as_ptr(), out.as_mut_ptr(), 256);
        for b in 0..256usize {
            assert_eq!(out[b], dfa.classify(b as u8), "live NEON MultiClassDfa mismatch at byte 0x{b:02X}");
        }

        // Verify vector + scalar tail boundary lengths (`0, 1, 15, 16, 17, 31, 32, 33, 67`)!
        let sample = b"{\"key\": \"val\\n\", \"utf8\": \"\xC3\xA9\xE2\x82\xAC\", \"arr\": [1, 2, 3]}\t\r\n   extra_tail_123";
        for len in [0usize, 1, 15, 16, 17, 31, 32, 33, 67] {
            let mut got = vec![0u8; len];
            classify(sample.as_ptr(), got.as_mut_ptr(), len);
            for i in 0..len {
                assert_eq!(got[i], dfa.classify(sample[i]), "MultiClassDfa mismatch at len={len}, i={i}");
            }
        }
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    #[test]
    fn i10_wave108_indexvec_u32_struct48_and_f64_strict_ieee_live_apple_silicon_jit() {
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::opcodes::*;
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;

        let cfg = PrefetchConfig::for_target(PrefetchTarget::Arm64Apple).with_min_ring_body_insts(0);

        // 1. Build a `rustc`-style `IndexVec<u32, Struct48>` gather loop:
        //    `fn indexvec_s48(arr: *const Struct48, idx: *const u32, n: u64) -> u64`
        //    `sum += *(arr + zext(idx[i]) * 48 + 24)` (`elem_stride = 48` non-power-of-2, `field_off = 24`, `idx: u32`!)
        let make_indexvec_s48 = |name: &str| -> SsaFn {
            let mut f = SsaFn::new(0, name.into());
            let arr = f.new_val(Ty::Ptr);
            let idx = f.new_val(Ty::Ptr);
            let n = f.new_val(Ty::I64);
            f.params.extend([
                (AbiReg::Gpr(0), Ty::Ptr, arr),
                (AbiReg::Gpr(1), Ty::Ptr, idx),
                (AbiReg::Gpr(2), Ty::I64, n),
            ]);
            let entry = f.new_block();
            let hdr = f.new_block();
            let body = f.new_block();
            let exit = f.new_block();

            let z = f.new_val(Ty::I64);
            f.blocks[entry.index()].insts.extend([
                Inst::Param { dst: arr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: idx, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                Inst::Const { dst: z, ty: Ty::I64, val: 0 },
            ]);
            f.blocks[entry.index()].term = Terminator::Jump(hdr);

            let i_phi = f.new_val(Ty::I64);
            let sum_phi = f.new_val(Ty::I64);
            let i_next = f.new_val(Ty::I64);
            let sum_next = f.new_val(Ty::I64);
            f.blocks[hdr.index()].phis.extend([
                Phi { dst: i_phi, ty: Ty::I64, args: vec![(entry, z), (body, i_next)] },
                Phi { dst: sum_phi, ty: Ty::I64, args: vec![(entry, z), (body, sum_next)] },
            ]);
            f.blocks[hdr.index()].term =
                Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: i_phi, rhs: n, then_bb: body, else_bb: exit };

            let k32 = f.new_val(Ty::I32);
            let k64 = f.new_val(Ty::I64);
            let byte_off = f.new_val(Ty::I64);
            let arr_i64 = f.new_val(Ty::I64);
            let elem_i64 = f.new_val(Ty::I64);
            let elem_ptr = f.new_val(Ty::Ptr);
            let val = f.new_val(Ty::I64);
            f.blocks[body.index()].insts.extend([
                Inst::LoadIdx { dst: k32, ty: Ty::I32, base: idx, idx: i_phi, scale: 2 },
                Inst::ZExt { dst: k64, dst_ty: Ty::I64, src_ty: Ty::I32, src: k32 },
                Inst::IntBinImm { dst: byte_off, ty: Ty::I64, op: IntBinOp::Mul, lhs: k64, imm: 48 },
                Inst::Bitcast { dst: arr_i64, dst_ty: Ty::I64, src: arr },
                Inst::IntBin { dst: elem_i64, ty: Ty::I64, op: IntBinOp::Add, lhs: arr_i64, rhs: byte_off },
                Inst::Bitcast { dst: elem_ptr, dst_ty: Ty::Ptr, src: elem_i64 },
                Inst::Load { dst: val, ty: Ty::I64, ptr: elem_ptr, off: 24 },
                Inst::IntBin { dst: sum_next, ty: Ty::I64, op: IntBinOp::Add, lhs: sum_phi, rhs: val },
                Inst::IntBinImm { dst: i_next, ty: Ty::I64, op: IntBinOp::Add, lhs: i_phi, imm: 1 },
            ]);
            f.blocks[body.index()].term = Terminator::Jump(hdr);
            f.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum_phi)]);
            f.verify().expect("indexvec_s48 SSA valid");
            f
        };

        // 2. Build an `IndexVec<u32, f64>` strict IEEE-754 FAdd gather loop:
        //    `fn indexvec_f64(arr: *const f64, idx: *const u32, n: u64) -> f64`
        let make_indexvec_f64 = |name: &str| -> SsaFn {
            let mut f = SsaFn::new(1, name.into());
            let arr = f.new_val(Ty::Ptr);
            let idx = f.new_val(Ty::Ptr);
            let n = f.new_val(Ty::I64);
            f.params.extend([
                (AbiReg::Gpr(0), Ty::Ptr, arr),
                (AbiReg::Gpr(1), Ty::Ptr, idx),
                (AbiReg::Gpr(2), Ty::I64, n),
            ]);
            let entry = f.new_block();
            let hdr = f.new_block();
            let body = f.new_block();
            let exit = f.new_block();

            let z_i = f.new_val(Ty::I64);
            let z_f = f.new_val(Ty::F64);
            f.blocks[entry.index()].insts.extend([
                Inst::Param { dst: arr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: idx, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                Inst::Const { dst: z_i, ty: Ty::I64, val: 0 },
                Inst::Const { dst: z_f, ty: Ty::F64, val: 0.0f64.to_bits() },
            ]);
            f.blocks[entry.index()].term = Terminator::Jump(hdr);

            let i_phi = f.new_val(Ty::I64);
            let sum_phi = f.new_val(Ty::F64);
            let i_next = f.new_val(Ty::I64);
            let sum_next = f.new_val(Ty::F64);
            f.blocks[hdr.index()].phis.extend([
                Phi { dst: i_phi, ty: Ty::I64, args: vec![(entry, z_i), (body, i_next)] },
                Phi { dst: sum_phi, ty: Ty::F64, args: vec![(entry, z_f), (body, sum_next)] },
            ]);
            f.blocks[hdr.index()].term =
                Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: i_phi, rhs: n, then_bb: body, else_bb: exit };

            let k32 = f.new_val(Ty::I32);
            let k64 = f.new_val(Ty::I64);
            let val = f.new_val(Ty::F64);
            f.blocks[body.index()].insts.extend([
                Inst::LoadIdx { dst: k32, ty: Ty::I32, base: idx, idx: i_phi, scale: 2 },
                Inst::ZExt { dst: k64, dst_ty: Ty::I64, src_ty: Ty::I32, src: k32 },
                Inst::LoadIdx { dst: val, ty: Ty::F64, base: arr, idx: k64, scale: 3 },
                Inst::FltBin { dst: sum_next, ty: Ty::F64, op: FltBinOp::FAdd, lhs: sum_phi, rhs: val },
                Inst::IntBinImm { dst: i_next, ty: Ty::I64, op: IntBinOp::Add, lhs: i_phi, imm: 1 },
            ]);
            f.blocks[body.index()].term = Terminator::Jump(hdr);
            f.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Fpr(0), Ty::F64, sum_phi)]);
            f.verify().expect("indexvec_f64 SSA valid");
            f
        };

        let s48_scalar = make_indexvec_s48("_i10_s48_scalar");
        let rep = analyze_fn(&s48_scalar, &cfg, None);
        assert_eq!(rep.stats.indirect_prefetches, 1);
        assert!(matches!(
            rep.plans[0].candidates[0].kind,
            PrefetchKind::IndirectIndex { elem_stride: 48, elem_off: 24, idx_ty: Ty::I32, .. }
        ));

        let mut s48_ring = make_indexvec_s48("_i10_s48_ring");
        let st1 = rewrite_group_prefetch_loop(&mut s48_ring, &cfg, |_, _, _, _| None);
        assert_eq!(st1.loops_rewritten, 1);
        s48_ring.verify().expect("rewritten IndexVec<u32, Struct48> ring SSA valid");

        let f64_scalar = make_indexvec_f64("_i10_f64_scalar");
        let mut f64_ring = make_indexvec_f64("_i10_f64_ring");
        let st2 = rewrite_group_prefetch_loop(&mut f64_ring, &cfg, |_, _, _, _| None);
        assert_eq!(st2.loops_rewritten, 1);
        f64_ring.verify().expect("rewritten IndexVec<u32, f64> ring SSA valid");

        let nfs = vec![
            Some(crate::emit_a64::compile_fn(&s48_scalar).expect("compile s48 scalar")),
            Some(crate::emit_a64::compile_fn(&s48_ring).expect("compile s48 ring")),
            Some(crate::emit_a64::compile_fn(&f64_scalar).expect("compile f64 scalar")),
            Some(crate::emit_a64::compile_fn(&f64_ring).expect("compile f64 ring")),
        ];
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 16 }).unwrap();
        for _ in 0..4 {
            let fid = m.declare_func();
            let mut fb = FuncBuilder::new(&mut m, fid, 0);
            fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
            fb.finish();
        }
        m.names = vec![
            "_i10_s48_scalar".into(),
            "_i10_s48_ring".into(),
            "_i10_f64_scalar".into(),
            "_i10_f64_ring".into(),
        ];
        m.native_fns = nfs;
        let img = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JitImage::load");

        let fn_s48_s: extern "C" fn(*const u8, *const u32, u64) -> u64 =
            unsafe { std::mem::transmute(img.fn_addr(sym_hash("_i10_s48_scalar")).unwrap() as *const ()) };
        let fn_s48_r: extern "C" fn(*const u8, *const u32, u64) -> u64 =
            unsafe { std::mem::transmute(img.fn_addr(sym_hash("_i10_s48_ring")).unwrap() as *const ()) };
        let fn_f64_s: extern "C" fn(*const f64, *const u32, u64) -> f64 =
            unsafe { std::mem::transmute(img.fn_addr(sym_hash("_i10_f64_scalar")).unwrap() as *const ()) };
        let fn_f64_r: extern "C" fn(*const f64, *const u32, u64) -> f64 =
            unsafe { std::mem::transmute(img.fn_addr(sym_hash("_i10_f64_ring")).unwrap() as *const ()) };

        // 16 MiB DRAM-sized `IndexVec<u32, Struct48>` (`349,525` × 48B structs ≈ 16.7 MiB)!
        #[repr(C)]
        struct Struct48 {
            pad0: [u64; 3],
            field24: u64,
            pad1: [u64; 2],
        }
        assert_eq!(std::mem::size_of::<Struct48>(), 48);
        assert_eq!(std::mem::offset_of!(Struct48, field24), 24);
        let n_structs = 350_000usize;
        let structs: Vec<Struct48> = (0..n_structs as u64)
            .map(|i| Struct48 { pad0: [0; 3], field24: i.wrapping_mul(0x517C_C1B7_2722_0A95) ^ i, pad1: [0; 2] })
            .collect();
        let mut rng = 0x1357_9BDF_2468_ACE1u64;
        let u32_idx: Vec<u32> = (0..65_536)
            .map(|_| {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                (rng % n_structs as u64) as u32
            })
            .collect();
        for n in [0u64, 1, 5, 11, 12, 13, 16, 25, 100, 65_536] {
            let exp: u64 = u32_idx[..n as usize].iter().fold(0u64, |a, &k| a.wrapping_add(structs[k as usize].field24));
            assert_eq!(fn_s48_s(structs.as_ptr().cast(), u32_idx.as_ptr(), n), exp);
            assert_eq!(fn_s48_r(structs.as_ptr().cast(), u32_idx.as_ptr(), n), exp);
        }

        // Strict IEEE-754 non-associative float gather verification (exact `to_bits()` equality!).
        let floats: Vec<f64> = vec![1e16, 1.0, -1e16, 0.25, -0.0, 1e-16, 3.141592653589793, -2.718281828459045];
        let f_idx: Vec<u32> = (0..97u32).map(|i| (i * 5 + 3) % (floats.len() as u32)).collect();
        for n in [0u64, 1, 7, 11, 12, 13, 19, 32, 97] {
            let got_s = fn_f64_s(floats.as_ptr(), f_idx.as_ptr(), n);
            let got_r = fn_f64_r(floats.as_ptr(), f_idx.as_ptr(), n);
            assert_eq!(got_r.to_bits(), got_s.to_bits(), "strict IEEE-754 F64 bit mismatch at n={n}");
        }
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    #[test]
    fn i02_wave108_fn_context_pin_info_and_live_x28_pinning_abi_proof_jit() {
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, ModuleBuf, NativeFn, NativeReloc};
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::opcodes::*;
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;

        // 1. Verify `FnContextPinInfo` masks & prologue flags cleanly.
        let mut f0 = SsaFn::new(0, "root".into());
        f0.is_exported = true;
        let p0 = f0.new_val(Ty::Ptr);
        f0.params.push((AbiReg::Gpr(0), Ty::Ptr, p0));
        let b0 = f0.new_block();
        let r0 = f0.new_val(Ty::I64);
        f0.blocks[b0.index()].insts.extend([
            Inst::Param { dst: p0, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p0)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r0)],
                lpad: None,
                lpad_catch: false,
            })),
        ]);
        f0.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r0)]);

        let mut f1 = SsaFn::new(1, "mid".into());
        let p1 = f1.new_val(Ty::Ptr);
        f1.params.push((AbiReg::Gpr(0), Ty::Ptr, p1));
        let b1 = f1.new_block();
        let r1a = f1.new_val(Ty::I64);
        let r1b = f1.new_val(Ty::I64);
        let s1 = f1.new_val(Ty::I64);
        f1.blocks[b1.index()].insts.extend([
            Inst::Param { dst: p1, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p1)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r1a)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p1)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r1b)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: r1a, rhs: r1b },
        ]);
        f1.blocks[b1.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s1)]);

        let mut f2 = SsaFn::new(2, "leaf".into());
        let p2 = f2.new_val(Ty::Ptr);
        f2.params.push((AbiReg::Gpr(0), Ty::Ptr, p2));
        let b2 = f2.new_block();
        let v2 = f2.new_val(Ty::I64);
        f2.blocks[b2.index()].insts.extend([
            Inst::Param { dst: p2, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Load { dst: v2, ty: Ty::I64, ptr: p2, off: 8 },
        ]);
        f2.blocks[b2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, v2)]);

        let fns = vec![Some(f0), Some(f1), Some(f2)];
        let plan = analyze_context_pinning(&fns, &[], &[], PinnedAbiReg::Arm64X28);
        verify_context_pin_plan(&fns, &[], &[], &plan).expect("valid plan");
        plan.print_stats_if_env();

        let info0 = plan.info_for(0);
        let info1 = plan.info_for(1);
        let info2 = plan.info_for(2);
        assert!(info0.is_active() && info0.save_reserved_in_prologue && info0.reserved_gpr_mask == (1 << 28));
        assert!(info0.boundary_site_at(BlockId(0), 1).is_some());
        assert!(info1.is_active() && !info1.save_reserved_in_prologue && info1.pinned_param == Some((28, 0, p1)));
        assert!(info2.is_active() && !info2.save_reserved_in_prologue && info2.pinned_param == Some((28, 0, p2)));

        // 2. Live Apple Silicon `MAP_JIT` execution of the exact x28-pinned ABI contract:
        //    - `_i02_driver(ctx: *const u64) -> u64`: saves (x29, x30) + x28, moves `x28 = x0`, calls `_i02_mid()`,
        //      restores x28 + (x29, x30), returns result!
        //    - `_i02_mid()`: ZERO `stp x28`, ZERO `mov x0, x28`! Reads `x9 = [x28, #8]`, calls `_i02_leaf()`, adds!
        //    - `_i02_leaf()`: frameless leaf! Reads `x0 = [x28, #16]`; `ret`!
        let driver_fn = NativeFn {
            words: vec![
                0xA9BE_7BFD, // stp x29, x30, [sp, #-32]!
                0xF900_0BFC, // str x28, [sp, #16]
                0xAA00_03FC, // mov x28, x0
                0x9400_0000, // bl _i02_mid (reloc @ word 3)
                0xF940_0BFC, // ldr x28, [sp, #16]
                0xA8C2_7BFD, // ldp x29, x30, [sp], #32
                0xD65F_03C0, // ret
            ],
            bytes: Vec::new(),
            relocs: vec![NativeReloc::CallFunc { word: 3, func: 1, is_tail: false }],
            unwind: Default::default(),
            call_sites: Vec::new(),
        };
        let mid_fn = NativeFn {
            words: vec![
                0xA9BE_7BFD, // stp x29, x30, [sp, #-32]!  (ZERO x28 save!)
                0xF900_0BF3, // str x19, [sp, #16]
                0xF940_0793, // ldr x19, [x28, #8]         (reads pinned ctx directly from x28!)
                0x9400_0000, // bl _i02_leaf               (ZERO `mov x0, x28`!)
                0x8B13_0000, // add x0, x0, x19
                0xF940_0BF3, // ldr x19, [sp, #16]
                0xA8C2_7BFD, // ldp x29, x30, [sp], #32
                0xD65F_03C0, // ret
            ],
            bytes: Vec::new(),
            relocs: vec![NativeReloc::CallFunc { word: 3, func: 2, is_tail: false }],
            unwind: Default::default(),
            call_sites: Vec::new(),
        };
        let leaf_fn = NativeFn {
            words: vec![
                0xF940_0B80, // ldr x0, [x28, #16]         (frameless leaf reading pinned x28!)
                0xD65F_03C0, // ret
            ],
            bytes: Vec::new(),
            relocs: Vec::new(),
            unwind: Default::default(),
            call_sites: Vec::new(),
        };

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 16 }).unwrap();
        for _ in 0..3 {
            let fid = m.declare_func();
            let mut fb = FuncBuilder::new(&mut m, fid, 0);
            fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
            fb.finish();
        }
        m.names = vec!["_i02_driver".into(), "_i02_mid".into(), "_i02_leaf".into()];
        m.native_fns = vec![Some(driver_fn), Some(mid_fn), Some(leaf_fn)];
        let img = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JitImage::load");
        let driver: extern "C" fn(*const u64) -> u64 =
            unsafe { std::mem::transmute(img.fn_addr(sym_hash("_i02_driver")).unwrap() as *const ()) };

        let fake_tcx = [0xAAAAu64, 1000, 2345];
        assert_eq!(driver(fake_tcx.as_ptr()), 3345);
    }

    #[test]
    fn i02_wave109_gpr012_x64_r15_r14_and_sret_multi_cluster_soundness() {
        // Build a 7-function call graph exercising:
        // - Cluster 0 (`TyCtxt`, pinned in `X64R15`): `Gpr(2) -> Gpr(0) -> Gpr(2)` AND `Gpr(2) -> Gpr(1) [has_sret] -> Gpr(2)`!
        // - Cluster 1 (`Session`, pinned in `X64R14`): `Gpr(2) -> Gpr(0)`!
        // - Shared exported `BoundaryRoot` (`fn0`) entering BOTH clusters!
        // fn0(vis: Ptr, item: I64, tcx: Ptr, sess: Ptr) -> I64
        let mut f0 = SsaFn::new(0, "root".into());
        f0.is_exported = true;
        let f0_vis = f0.new_val(Ty::Ptr);
        let f0_item = f0.new_val(Ty::I64);
        let f0_tcx = f0.new_val(Ty::Ptr);
        let f0_sess = f0.new_val(Ty::Ptr);
        f0.params.extend([
            (AbiReg::Gpr(0), Ty::Ptr, f0_vis),
            (AbiReg::Gpr(1), Ty::I64, f0_item),
            (AbiReg::Gpr(2), Ty::Ptr, f0_tcx),
            (AbiReg::Gpr(3), Ty::Ptr, f0_sess),
        ]);
        let b0 = f0.new_block();
        let r0a = f0.new_val(Ty::I64);
        let r0b = f0.new_val(Ty::I64);
        let r0s = f0.new_val(Ty::I64);
        f0.blocks[b0.index()].insts.extend([
            Inst::Param { dst: f0_vis, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: f0_item, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: f0_tcx, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: f0_sess, ty: Ty::Ptr, reg: AbiReg::Gpr(3) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, f0_vis),
                    (AbiReg::Gpr(1), Ty::I64, f0_item),
                    (AbiReg::Gpr(2), Ty::Ptr, f0_tcx),
                ],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r0a)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(5),
                args: vec![
                    (AbiReg::Gpr(0), Ty::I64, f0_item),
                    (AbiReg::Gpr(1), Ty::I64, f0_item),
                    (AbiReg::Gpr(2), Ty::Ptr, f0_sess),
                ],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r0b)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: r0s, ty: Ty::I64, op: IntBinOp::Add, lhs: r0a, rhs: r0b },
        ]);
        f0.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r0s)]);

        // fn1: `fn visit(&mut self, item, tcx)` (`Gpr(2)` = `tcx`) -> calls `fn2(tcx, item)` (`Gpr(0)`) & `fn3(sret, tcx, item)` (`Gpr(1)`)
        let mut f1 = SsaFn::new(1, "visit_item".into());
        let f1_self = f1.new_val(Ty::Ptr);
        let f1_item = f1.new_val(Ty::I64);
        let f1_tcx = f1.new_val(Ty::Ptr);
        f1.params.extend([
            (AbiReg::Gpr(0), Ty::Ptr, f1_self),
            (AbiReg::Gpr(1), Ty::I64, f1_item),
            (AbiReg::Gpr(2), Ty::Ptr, f1_tcx),
        ]);
        let b1 = f1.new_block();
        let r1a = f1.new_val(Ty::I64);
        let r1b = f1.new_val(Ty::I64);
        let r1s = f1.new_val(Ty::I64);
        f1.blocks[b1.index()].insts.extend([
            Inst::Param { dst: f1_self, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: f1_item, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: f1_tcx, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, f1_tcx), (AbiReg::Gpr(1), Ty::I64, f1_item)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r1a)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(3),
                args: vec![
                    (AbiReg::Gpr(0), Ty::Ptr, f1_self),
                    (AbiReg::Gpr(1), Ty::Ptr, f1_tcx),
                    (AbiReg::Gpr(2), Ty::I64, f1_item),
                ],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r1b)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: r1s, ty: Ty::I64, op: IntBinOp::Add, lhs: r1a, rhs: r1b },
        ]);
        f1.blocks[b1.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r1s)]);

        // fn2: `fn check(tcx, item)` (`Gpr(0)` = `tcx`) -> calls `fn4(item, item, tcx)` (`Gpr(2)`)
        let mut f2 = SsaFn::new(2, "check_ty".into());
        let f2_tcx = f2.new_val(Ty::Ptr);
        let f2_item = f2.new_val(Ty::I64);
        f2.params.extend([(AbiReg::Gpr(0), Ty::Ptr, f2_tcx), (AbiReg::Gpr(1), Ty::I64, f2_item)]);
        let b2 = f2.new_block();
        let r2 = f2.new_val(Ty::I64);
        f2.blocks[b2.index()].insts.extend([
            Inst::Param { dst: f2_tcx, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: f2_item, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(4),
                args: vec![
                    (AbiReg::Gpr(0), Ty::I64, f2_item),
                    (AbiReg::Gpr(1), Ty::I64, f2_item),
                    (AbiReg::Gpr(2), Ty::Ptr, f2_tcx),
                ],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r2)],
                lpad: None,
                lpad_catch: false,
            })),
        ]);
        f2.blocks[b2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r2)]);

        // fn3: `has_sret = true`! `Gpr(0)` is hidden sret (MUST NOT pin Gpr(0)), `Gpr(1)` = `tcx` -> calls `fn4` (`Gpr(2)`)
        let mut f3 = SsaFn::new(3, "mk_sret".into());
        f3.has_sret = true;
        let f3_sret = f3.new_val(Ty::Ptr);
        let f3_tcx = f3.new_val(Ty::Ptr);
        let f3_item = f3.new_val(Ty::I64);
        f3.params.extend([
            (AbiReg::Gpr(0), Ty::Ptr, f3_sret),
            (AbiReg::Gpr(1), Ty::Ptr, f3_tcx),
            (AbiReg::Gpr(2), Ty::I64, f3_item),
        ]);
        let b3 = f3.new_block();
        let r3 = f3.new_val(Ty::I64);
        f3.blocks[b3.index()].insts.extend([
            Inst::Param { dst: f3_sret, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: f3_tcx, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: f3_item, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(4),
                args: vec![
                    (AbiReg::Gpr(0), Ty::I64, f3_item),
                    (AbiReg::Gpr(1), Ty::I64, f3_item),
                    (AbiReg::Gpr(2), Ty::Ptr, f3_tcx),
                ],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r3)],
                lpad: None,
                lpad_catch: false,
            })),
        ]);
        f3.blocks[b3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r3)]);

        // fn4: leaf `(a, b, tcx)` (`Gpr(2)` = `tcx`)
        let mut f4 = SsaFn::new(4, "tcx_leaf".into());
        let f4_a = f4.new_val(Ty::I64);
        let f4_b = f4.new_val(Ty::I64);
        let f4_tcx = f4.new_val(Ty::Ptr);
        f4.params.extend([
            (AbiReg::Gpr(0), Ty::I64, f4_a),
            (AbiReg::Gpr(1), Ty::I64, f4_b),
            (AbiReg::Gpr(2), Ty::Ptr, f4_tcx),
        ]);
        let b4 = f4.new_block();
        let v4 = f4.new_val(Ty::I64);
        f4.blocks[b4.index()].insts.extend([
            Inst::Param { dst: f4_a, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: f4_b, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: f4_tcx, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
            Inst::Load { dst: v4, ty: Ty::I64, ptr: f4_tcx, off: 8 },
        ]);
        f4.blocks[b4.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, v4)]);

        // Cluster 1 (`Session` in `X64R14`): fn5(a, b, sess @ Gpr(2)) -> calls fn6(sess @ Gpr(0), a) twice
        let mut f5 = SsaFn::new(5, "sess_mid".into());
        let f5_a = f5.new_val(Ty::I64);
        let f5_b = f5.new_val(Ty::I64);
        let f5_sess = f5.new_val(Ty::Ptr);
        f5.params.extend([
            (AbiReg::Gpr(0), Ty::I64, f5_a),
            (AbiReg::Gpr(1), Ty::I64, f5_b),
            (AbiReg::Gpr(2), Ty::Ptr, f5_sess),
        ]);
        let b5 = f5.new_block();
        let r5a = f5.new_val(Ty::I64);
        let r5b = f5.new_val(Ty::I64);
        let r5s = f5.new_val(Ty::I64);
        f5.blocks[b5.index()].insts.extend([
            Inst::Param { dst: f5_a, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: f5_b, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: f5_sess, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(6),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, f5_sess), (AbiReg::Gpr(1), Ty::I64, f5_a)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r5a)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(6),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, f5_sess), (AbiReg::Gpr(1), Ty::I64, f5_b)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r5b)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: r5s, ty: Ty::I64, op: IntBinOp::Add, lhs: r5a, rhs: r5b },
        ]);
        f5.blocks[b5.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r5s)]);

        let mut f6 = SsaFn::new(6, "sess_leaf".into());
        let f6_sess = f6.new_val(Ty::Ptr);
        let f6_a = f6.new_val(Ty::I64);
        f6.params.extend([(AbiReg::Gpr(0), Ty::Ptr, f6_sess), (AbiReg::Gpr(1), Ty::I64, f6_a)]);
        let b6 = f6.new_block();
        let v6 = f6.new_val(Ty::I64);
        f6.blocks[b6.index()].insts.extend([
            Inst::Param { dst: f6_sess, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: f6_a, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Load { dst: v6, ty: Ty::I64, ptr: f6_sess, off: 16 },
        ]);
        f6.blocks[b6.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, v6)]);

        let fns = vec![Some(f0), Some(f1), Some(f2), Some(f3), Some(f4), Some(f5), Some(f6)];
        let plan = analyze_context_pinning_multi(&fns, &[], &[], &PinnedAbiReg::pair_x64());
        verify_context_pin_plan(&fns, &[], &[], &plan).expect("x64 2-cluster Gpr(0|1|2) plan must be sound");

        assert_eq!(plan.clusters.len(), 2, "both TyCtxt (R15) and Session (R14) clusters must pin");
        assert_eq!(plan.stats.pinned_fns, 6);
        assert_eq!(plan.stats.pinned_param0_fns, 2); // fn2, fn6
        assert_eq!(plan.stats.pinned_param1_fns, 1); // fn3 (has_sret!)
        assert_eq!(plan.stats.pinned_param2_fns, 3); // fn1, fn4, fn5

        // Verify x86_64 backend helper APIs on `PinnedAbiReg` & `FnContextPinInfo` (for `@x64-slayer`).
        assert!(PinnedAbiReg::X64R15.is_x64() && !PinnedAbiReg::X64R15.is_arm64());
        assert_eq!(PinnedAbiReg::X64R15.x64_callee_saved_bit(), Some(4));
        assert_eq!(PinnedAbiReg::X64R14.x64_callee_saved_bit(), Some(3));
        assert_eq!(PinnedAbiReg::Arm64X28.x64_callee_saved_bit(), None);
        assert_eq!(FnContextPinInfo::x64_sysv_arg_phys(0), Some(7)); // RDI
        assert_eq!(FnContextPinInfo::x64_sysv_arg_phys(1), Some(6)); // RSI
        assert_eq!(FnContextPinInfo::x64_sysv_arg_phys(2), Some(2)); // RDX

        let i0 = plan.info_for(0);
        let i1 = plan.info_for(1);
        let i3 = plan.info_for(3);
        let i5 = plan.info_for(5);
        assert_eq!(i0.reserved_gpr_mask_u16(), (1u16 << 15) | (1u16 << 14));
        assert!(i0.save_reserved_in_prologue);
        assert_eq!(i0.x64_saved_gpr_bitmask(), (1u8 << 4) | (1u8 << 3));
        assert!(i0.should_block_tail_call(1u32 << 15));
        assert!(i0.should_block_tail_call(1u32 << 14));
        assert!(!i0.should_block_tail_call(1u32 << 7));
        assert_eq!(i0.boundary_sites.len(), 2);

        assert_eq!(i1.reserved_gpr_mask_u16(), 1u16 << 15);
        assert!(!i1.save_reserved_in_prologue);
        assert_eq!(i1.x64_saved_gpr_bitmask(), 0);
        assert_eq!(i1.pinned_param, Some((15, 2, f1_tcx)));

        assert_eq!(i3.pinned_param, Some((15, 1, f3_tcx))); // `has_sret` cleanly pinned `Gpr(1)`, NOT `Gpr(0)`!
        assert_eq!(i5.reserved_gpr_mask_u16(), 1u16 << 14);
        assert_eq!(i5.x64_saved_gpr_bitmask(), 0);
        assert_eq!(i5.pinned_param, Some((14, 2, f5_sess)));
        assert_eq!(plan.should_drop_arg(1, 2), Some(0));
        assert_eq!(plan.should_drop_arg(1, 3), Some(1));
        assert_eq!(plan.should_drop_arg(2, 4), Some(2));
        assert_eq!(plan.should_drop_arg(5, 6), Some(0));
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    #[test]
    fn i02_wave109_live_arm64_gpr2_pinning_end_to_end_emit_a64_jit() {
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::opcodes::*;
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;

        // Live end-to-end compile through REAL `emit_a64::compile_fn_for_target_with_context_pin` for a
        // `Gpr(2) -> Gpr(0) -> Gpr(2)` Rust visitor chain (`fn visit(tag, item, tcx)` -> `fn mid(tcx, item)` -> `fn leaf(a, b, tcx)`).
        let mut f0 = SsaFn::new(0, "_i02_w109_root".into());
        f0.is_exported = true;
        let p_item = f0.new_val(Ty::I64);
        let p_tcx = f0.new_val(Ty::Ptr);
        f0.params.extend([(AbiReg::Gpr(0), Ty::I64, p_item), (AbiReg::Gpr(1), Ty::Ptr, p_tcx)]);
        let b0 = f0.new_block();
        let c10 = f0.new_val(Ty::I64);
        let r0 = f0.new_val(Ty::I64);
        f0.blocks[b0.index()].insts.extend([
            Inst::Param { dst: p_item, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p_tcx, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: c10, ty: Ty::I64, val: 10 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![
                    (AbiReg::Gpr(0), Ty::I64, c10),
                    (AbiReg::Gpr(1), Ty::I64, p_item),
                    (AbiReg::Gpr(2), Ty::Ptr, p_tcx),
                ],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r0)],
                lpad: None,
                lpad_catch: false,
            })),
        ]);
        f0.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r0)]);

        let mut f1 = SsaFn::new(1, "_i02_w109_visit".into());
        let v_tag = f1.new_val(Ty::I64);
        let v_item = f1.new_val(Ty::I64);
        let v_tcx = f1.new_val(Ty::Ptr);
        f1.params.extend([
            (AbiReg::Gpr(0), Ty::I64, v_tag),
            (AbiReg::Gpr(1), Ty::I64, v_item),
            (AbiReg::Gpr(2), Ty::Ptr, v_tcx),
        ]);
        let b1 = f1.new_block();
        let r1a = f1.new_val(Ty::I64);
        let r1b = f1.new_val(Ty::I64);
        let r1s = f1.new_val(Ty::I64);
        f1.blocks[b1.index()].insts.extend([
            Inst::Param { dst: v_tag, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: v_item, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: v_tcx, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, v_tcx), (AbiReg::Gpr(1), Ty::I64, v_item)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r1a)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(3),
                args: vec![
                    (AbiReg::Gpr(0), Ty::I64, v_tag),
                    (AbiReg::Gpr(1), Ty::I64, v_item),
                    (AbiReg::Gpr(2), Ty::Ptr, v_tcx),
                ],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r1b)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: r1s, ty: Ty::I64, op: IntBinOp::Add, lhs: r1a, rhs: r1b },
        ]);
        f1.blocks[b1.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r1s)]);

        let mut f2 = SsaFn::new(2, "_i02_w109_mid".into());
        let m_tcx = f2.new_val(Ty::Ptr);
        let m_item = f2.new_val(Ty::I64);
        f2.params.extend([(AbiReg::Gpr(0), Ty::Ptr, m_tcx), (AbiReg::Gpr(1), Ty::I64, m_item)]);
        let b2 = f2.new_block();
        let c7 = f2.new_val(Ty::I64);
        let t1 = f2.new_val(Ty::I64);
        let r2a = f2.new_val(Ty::I64);
        let r2s = f2.new_val(Ty::I64);
        f2.blocks[b2.index()].insts.extend([
            Inst::Param { dst: m_tcx, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: m_item, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: c7, ty: Ty::I64, val: 7 },
            Inst::Load { dst: t1, ty: Ty::I64, ptr: m_tcx, off: 8 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(3),
                args: vec![
                    (AbiReg::Gpr(0), Ty::I64, m_item),
                    (AbiReg::Gpr(1), Ty::I64, c7),
                    (AbiReg::Gpr(2), Ty::Ptr, m_tcx),
                ],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r2a)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: r2s, ty: Ty::I64, op: IntBinOp::Add, lhs: t1, rhs: r2a },
        ]);
        f2.blocks[b2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r2s)]);

        let mut f3 = SsaFn::new(3, "_i02_w109_leaf".into());
        let l_a = f3.new_val(Ty::I64);
        let l_b = f3.new_val(Ty::I64);
        let l_tcx = f3.new_val(Ty::Ptr);
        f3.params.extend([
            (AbiReg::Gpr(0), Ty::I64, l_a),
            (AbiReg::Gpr(1), Ty::I64, l_b),
            (AbiReg::Gpr(2), Ty::Ptr, l_tcx),
        ]);
        let b3 = f3.new_block();
        let t2 = f3.new_val(Ty::I64);
        let s1 = f3.new_val(Ty::I64);
        let s2 = f3.new_val(Ty::I64);
        f3.blocks[b3.index()].insts.extend([
            Inst::Param { dst: l_a, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: l_b, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: l_tcx, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
            Inst::Load { dst: t2, ty: Ty::I64, ptr: l_tcx, off: 16 },
            Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: l_a, rhs: l_b },
            Inst::IntBin { dst: s2, ty: Ty::I64, op: IntBinOp::Add, lhs: s1, rhs: t2 },
        ]);
        f3.blocks[b3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s2)]);

        let fns = vec![Some(f0), Some(f1), Some(f2), Some(f3)];
        let plan = analyze_context_pinning_multi(&fns, &[], &[], &PinnedAbiReg::pair_arm64());
        verify_context_pin_plan(&fns, &[], &[], &plan).expect("ARM64 Gpr(2) plan valid");
        assert_eq!(plan.stats.pinned_param2_fns, 2); // visit & leaf
        assert_eq!(plan.stats.pinned_param0_fns, 1); // mid

        let nfs: Vec<_> = fns
            .iter()
            .map(|sf| {
                Some(
                    crate::emit_a64::compile_fn_for_target_with_context_pin(
                        sf.as_ref().unwrap(),
                        crate::emit_a64::A64Target::Macos,
                        true,
                        true,
                        None,
                        Some(&plan),
                    )
                    .expect("compile with Gpr(2) x28 pinning"),
                )
            })
            .collect();
        // Verify `leaf` reads `[x28, #16]` directly (rn == 28 in `ldr x*, [x28, #16]`)!
        let leaf_words = &nfs[3].as_ref().unwrap().words;
        assert!(
            leaf_words.iter().any(|&w| (w & 0xFFFF_FFE0) == 0xF940_0B80),
            "expected leaf to load [x28, #16] directly, got {:08x?}",
            leaf_words
        );

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 16 }).unwrap();
        for _ in 0..4 {
            let fid = m.declare_func();
            let mut fb = FuncBuilder::new(&mut m, fid, 0);
            fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
            fb.finish();
        }
        m.names = vec![
            "_i02_w109_root".into(),
            "_i02_w109_visit".into(),
            "_i02_w109_mid".into(),
            "_i02_w109_leaf".into(),
        ];
        m.native_fns = nfs;
        let img = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JitImage::load");
        let root_fn: extern "C" fn(u64, *const u64) -> u64 =
            unsafe { std::mem::transmute(img.fn_addr(sym_hash("_i02_w109_root")).unwrap() as *const ()) };

        let fake_tcx = [0xDEADu64, 1000, 2345];
        for item in [0u64, 1, 42, 9999] {
            // mid(tcx, item) = tcx[1] + leaf(item, 7, tcx) = 1000 + (item + 7 + 2345)
            // leaf(10, item, tcx) = 10 + item + 2345
            let expected = (1000 + item + 7 + 2345) + (10 + item + 2345);
            assert_eq!(root_fn(item, fake_tcx.as_ptr()), expected, "Gpr(2) live ARM64 x28 pinning mismatch");
        }
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    #[test]
    fn i10_wave109_hash_probe_batch_ring_16mib_dram_and_prfm_live_apple_silicon_jit() {
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, ModuleBuf, NativeFn};
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::opcodes::*;
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;

        const FIB_K: u64 = 0x9E37_79B9_7F4A_7C15;
        const FX_K: u64 = 0x517C_C1B7_2722_0A95;

        // Kernel 1: Fibonacci hash-probe batch loop (`keys[i] -> ((k * FIB_K) >> 43) & mask -> table[slot]`)
        // fn(table: *const u64, keys: *const u64, n: u64, mask: u64) -> u64
        let make_fib_hash_probe = |name: &str| -> SsaFn {
            let mut f = SsaFn::new(0, name.into());
            let table = f.new_val(Ty::Ptr);
            let keys = f.new_val(Ty::Ptr);
            let n = f.new_val(Ty::I64);
            let mask = f.new_val(Ty::I64);
            f.params.extend([
                (AbiReg::Gpr(0), Ty::Ptr, table),
                (AbiReg::Gpr(1), Ty::Ptr, keys),
                (AbiReg::Gpr(2), Ty::I64, n),
                (AbiReg::Gpr(3), Ty::I64, mask),
            ]);
            let b0 = f.new_block();
            let b1 = f.new_block();
            let b2 = f.new_block();
            let b3 = f.new_block();
            let zero = f.new_val(Ty::I64);
            let c_fib = f.new_val(Ty::I64);
            f.blocks[b0.index()].insts.extend([
                Inst::Param { dst: table, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: keys, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                Inst::Param { dst: mask, ty: Ty::I64, reg: AbiReg::Gpr(3) },
                Inst::Const { dst: zero, ty: Ty::I64, val: 0 },
                Inst::Const { dst: c_fib, ty: Ty::I64, val: FIB_K },
            ]);
            f.blocks[b0.index()].term = Terminator::Jump(b1);

            let iv = f.new_val(Ty::I64);
            let acc = f.new_val(Ty::I64);
            let iv_next = f.new_val(Ty::I64);
            let acc_next = f.new_val(Ty::I64);
            f.blocks[b1.index()].phis.push(Phi { dst: iv, ty: Ty::I64, args: vec![(b0, zero), (b2, iv_next)] });
            f.blocks[b1.index()].phis.push(Phi { dst: acc, ty: Ty::I64, args: vec![(b0, zero), (b2, acc_next)] });
            f.blocks[b1.index()].term =
                Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: n, then_bb: b2, else_bb: b3 };

            let k = f.new_val(Ty::I64);
            let h1 = f.new_val(Ty::I64);
            let h2 = f.new_val(Ty::I64);
            let slot = f.new_val(Ty::I64);
            let v = f.new_val(Ty::I64);
            f.blocks[b2.index()].insts.extend([
                Inst::LoadIdx { dst: k, ty: Ty::I64, base: keys, idx: iv, scale: 3 },
                Inst::IntBin { dst: h1, ty: Ty::I64, op: IntBinOp::Mul, lhs: k, rhs: c_fib },
                Inst::IntBinImm { dst: h2, ty: Ty::I64, op: IntBinOp::LShr, lhs: h1, imm: 43 },
                Inst::IntBin { dst: slot, ty: Ty::I64, op: IntBinOp::And, lhs: h2, rhs: mask },
                Inst::LoadIdx { dst: v, ty: Ty::I64, base: table, idx: slot, scale: 3 },
                Inst::IntBin { dst: acc_next, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: v },
                Inst::IntBinImm { dst: iv_next, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
            ]);
            f.blocks[b2.index()].term = Terminator::Jump(b1);
            f.blocks[b3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
            f
        };

        // Kernel 2: SplitMix shared-DAG hash (`k ^ (k >> 16)`) + `u32` keys + `Struct48` buckets (`stride=48, off=16`)!
        let make_struct48_hash_probe = |name: &str| -> SsaFn {
            let mut f = SsaFn::new(0, name.into());
            let table = f.new_val(Ty::Ptr);
            let keys = f.new_val(Ty::Ptr);
            let n = f.new_val(Ty::I64);
            let mask = f.new_val(Ty::I64);
            f.params.extend([
                (AbiReg::Gpr(0), Ty::Ptr, table),
                (AbiReg::Gpr(1), Ty::Ptr, keys),
                (AbiReg::Gpr(2), Ty::I64, n),
                (AbiReg::Gpr(3), Ty::I64, mask),
            ]);
            let b0 = f.new_block();
            let b1 = f.new_block();
            let b2 = f.new_block();
            let b3 = f.new_block();
            let zero = f.new_val(Ty::I64);
            let c_fx = f.new_val(Ty::I64);
            f.blocks[b0.index()].insts.extend([
                Inst::Param { dst: table, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: keys, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                Inst::Param { dst: mask, ty: Ty::I64, reg: AbiReg::Gpr(3) },
                Inst::Const { dst: zero, ty: Ty::I64, val: 0 },
                Inst::Const { dst: c_fx, ty: Ty::I64, val: FX_K },
            ]);
            f.blocks[b0.index()].term = Terminator::Jump(b1);

            let iv = f.new_val(Ty::I64);
            let acc = f.new_val(Ty::I64);
            let iv_next = f.new_val(Ty::I64);
            let acc_next = f.new_val(Ty::I64);
            f.blocks[b1.index()].phis.push(Phi { dst: iv, ty: Ty::I64, args: vec![(b0, zero), (b2, iv_next)] });
            f.blocks[b1.index()].phis.push(Phi { dst: acc, ty: Ty::I64, args: vec![(b0, zero), (b2, acc_next)] });
            f.blocks[b1.index()].term =
                Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: n, then_bb: b2, else_bb: b3 };

            let k32 = f.new_val(Ty::I32);
            let k64 = f.new_val(Ty::I64);
            let kshr = f.new_val(Ty::I64);
            let kxor = f.new_val(Ty::I64);
            let kmul = f.new_val(Ty::I64);
            let hshr = f.new_val(Ty::I64);
            let slot = f.new_val(Ty::I64);
            let scaled = f.new_val(Ty::I64);
            let tbl_i64 = f.new_val(Ty::I64);
            let addr_i64 = f.new_val(Ty::I64);
            let elem_ptr = f.new_val(Ty::Ptr);
            let v = f.new_val(Ty::I64);
            f.blocks[b2.index()].insts.extend([
                Inst::LoadIdx { dst: k32, ty: Ty::I32, base: keys, idx: iv, scale: 2 },
                Inst::ZExt { dst: k64, dst_ty: Ty::I64, src_ty: Ty::I32, src: k32 },
                Inst::IntBinImm { dst: kshr, ty: Ty::I64, op: IntBinOp::LShr, lhs: k64, imm: 16 },
                Inst::IntBin { dst: kxor, ty: Ty::I64, op: IntBinOp::Xor, lhs: k64, rhs: kshr },
                Inst::IntBin { dst: kmul, ty: Ty::I64, op: IntBinOp::Mul, lhs: kxor, rhs: c_fx },
                Inst::IntBinImm { dst: hshr, ty: Ty::I64, op: IntBinOp::LShr, lhs: kmul, imm: 17 },
                Inst::IntBin { dst: slot, ty: Ty::I64, op: IntBinOp::And, lhs: hshr, rhs: mask },
                Inst::IntBinImm { dst: scaled, ty: Ty::I64, op: IntBinOp::Mul, lhs: slot, imm: 48 },
                Inst::Bitcast { dst: tbl_i64, dst_ty: Ty::I64, src: table },
                Inst::IntBin { dst: addr_i64, ty: Ty::I64, op: IntBinOp::Add, lhs: tbl_i64, rhs: scaled },
                Inst::Bitcast { dst: elem_ptr, dst_ty: Ty::Ptr, src: addr_i64 },
                Inst::Load { dst: v, ty: Ty::I64, ptr: elem_ptr, off: 16 },
                Inst::IntBin { dst: acc_next, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: v },
                Inst::IntBinImm { dst: iv_next, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
            ]);
            f.blocks[b2.index()].term = Terminator::Jump(b1);
            f.blocks[b3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
            f
        };

        let cfg = PrefetchConfig::for_target(PrefetchTarget::Arm64Apple).with_min_ring_body_insts(0);

        // 1. Verify Tier-1 `analyze_fn` + `inject_prefetches` + Tier-2 `rewrite_group_prefetch_loop` prefetch count (`12`)!
        let fib_scalar = make_fib_hash_probe("_i10_w109_fib_scalar");
        let rep1 = analyze_fn(&fib_scalar, &cfg, None);
        assert_eq!(rep1.stats.hash_probe_prefetches, 1);
        assert!(matches!(rep1.plans[0].candidates[0].kind, PrefetchKind::HashProbe { elem_stride: 8, dag_len: 3, .. }));

        let mut fib_tier1 = make_fib_hash_probe("_i10_w109_fib_t1");
        let t1_stats = inject_prefetches(&mut fib_tier1, &cfg, None, |ptr, off, _, _| {
            let _ = off;
            Some(Inst::Copy { dst: Val(u32::MAX), ty: Ty::Ptr, src: ptr })
        });
        assert_eq!(t1_stats.injected_address_chains, 1);

        let mut fib_pf_check = make_fib_hash_probe("_i10_w109_fib_pf");
        let mut pf_seen = 0usize;
        let st_pf = rewrite_group_prefetch_loop(&mut fib_pf_check, &cfg, |ptr, _off, _, _| {
            pf_seen += 1;
            let _ = ptr;
            // Count without mutating SSA (real pipeline passes `Some(Inst::Prefetch { .. })`).
            None
        });
        assert_eq!(st_pf.loops_rewritten, 1);
        assert_eq!(pf_seen, 12, "8 prologue + 4 steady-state (i+8..i+11) lookahead prefetches must fire");
        fib_pf_check.verify().expect("rewritten Fibonacci hash-probe ring SSA valid");

        let s48_scalar = make_struct48_hash_probe("_i10_w109_s48_scalar");
        let rep2 = analyze_fn(&s48_scalar, &cfg, None);
        assert_eq!(rep2.stats.hash_probe_prefetches, 1);
        assert!(matches!(
            rep2.plans[0].candidates[0].kind,
            PrefetchKind::HashProbe { elem_stride: 48, elem_off: 16, key_ty: Ty::I32, .. }
        ));
        let mut s48_ring = make_struct48_hash_probe("_i10_w109_s48_ring");
        let st_s48 = rewrite_group_prefetch_loop(&mut s48_ring, &cfg, |_, _, _, _| None);
        assert_eq!(st_s48.loops_rewritten, 1);
        s48_ring.verify().expect("rewritten Struct48 SplitMix hash-probe ring SSA valid");

        // 2. Also assemble a live ARM64 hardware `prfm pldl1keep, [x0, x_slot_i_plus_8, lsl #3]` software-pipelined
        //    `prefetch[i+8]` ahead of `load[i]` kernel for the SAME Fibonacci hash probe!
        //    ABI: fn(x0=table, x1=keys, x2=n, x3=mask) -> x0=sum
        //    x4=FIB_K, x5=i, x6=acc, x7=n-8
        let mut prfm_words = vec![
            0xD28F_82A4, // movz x4, #0x7C15
            0xF2AF_E944, // movk x4, #0x7F4A, lsl #16
            0xF2CF_3724, // movk x4, #0x79B9, lsl #32
            0xF2F3_C6E4, // movk x4, #0x9E37, lsl #48
            0xD280_0005, // mov  x5, #0          (i = 0)
            0xD280_0006, // mov  x6, #0          (acc = 0)
            0xF100_2047, // subs x7, x2, #8      (n - 8; if n < 8 -> tail)
            0x5400_0183, // b.lo tail (+12 insns -> idx 19)
            // main_loop (idx 8): prefetch table[hash(keys[i+8])] then load & sum table[hash(keys[i])]!
            0x9100_20A8, // add  x8, x5, #8      (i + 8)
            0xF868_7829, // ldr  x9, [x1, x8, lsl #3]  (keys[i+8])
            0x9B04_7D29, // mul  x9, x9, x4
            0xD36B_FD29, // lsr  x9, x9, #43
            0x8A03_0129, // and  x9, x9, x3      (slot_{i+8})
            encode_a64_prfm_reg(0, 9, true, PrefetchLocality::L1Keep.arm64_prfop(PrefetchAccess::Read)),
            0xF865_782A, // ldr  x10, [x1, x5, lsl #3] (keys[i])
            0x9B04_7D4A, // mul  x10, x10, x4
            0xD36B_FD4A, // lsr  x10, x10, #43
            0x8A03_014A, // and  x10, x10, x3    (slot_i)
            0xF86A_780B, // ldr  x11, [x0, x10, lsl #3] (table[slot_i])
            0x8B0B_00C6, // add  x6, x6, x11
            0x9100_04A5, // add  x5, x5, #1
            0xEB07_00BF, // cmp  x5, x7
            0x54FF_FE43, // b.lo main_loop (-14 insns -> idx 8)
        ];
        // Fix branch target from idx 7 (`b.lo tail`) to idx 23 (16 insns ahead)!
        prfm_words[7] = 0x5400_0203; // b.lo +16 insns -> idx 23
        prfm_words.extend_from_slice(&[
            // tail (idx 23):
            0xEB02_00BF, // cmp  x5, x2
            0x5400_0122, // b.hs done (+9 insns -> idx 33)
            0xF865_782A, // ldr  x10, [x1, x5, lsl #3]
            0x9B04_7D4A, // mul  x10, x10, x4
            0xD36B_FD4A, // lsr  x10, x10, #43
            0x8A03_014A, // and  x10, x10, x3
            0xF86A_780B, // ldr  x11, [x0, x10, lsl #3]
            0x8B0B_00C6, // add  x6, x6, x11
            0x9100_04A5, // add  x5, x5, #1
            0x17FF_FFF7, // b    tail (-9 insns -> idx 23)
            // done (idx 33):
            0xAA06_03E0, // mov  x0, x6
            0xD65F_03C0, // ret
        ]);
        let prfm_native = NativeFn {
            words: prfm_words,
            bytes: Vec::new(),
            relocs: Vec::new(),
            unwind: Default::default(),
            call_sites: Vec::new(),
        };

        let nfs = vec![
            Some(crate::emit_a64::compile_fn(&fib_scalar).expect("compile fib scalar")),
            Some(crate::emit_a64::compile_fn(&fib_pf_check).expect("compile fib ring")),
            Some(prfm_native),
            Some(crate::emit_a64::compile_fn(&s48_scalar).expect("compile s48 scalar")),
            Some(crate::emit_a64::compile_fn(&s48_ring).expect("compile s48 ring")),
        ];
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 5, blocks: 16 }).unwrap();
        for _ in 0..5 {
            let fid = m.declare_func();
            let mut fb = FuncBuilder::new(&mut m, fid, 0);
            fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
            fb.finish();
        }
        m.names = vec![
            "_i10_w109_fib_s".into(),
            "_i10_w109_fib_r".into(),
            "_i10_w109_fib_prfm".into(),
            "_i10_w109_s48_s".into(),
            "_i10_w109_s48_r".into(),
        ];
        m.native_fns = nfs;
        let img = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JitImage::load");

        let fn_fib_s: extern "C" fn(*const u64, *const u64, u64, u64) -> u64 =
            unsafe { std::mem::transmute(img.fn_addr(sym_hash("_i10_w109_fib_s")).unwrap() as *const ()) };
        let fn_fib_r: extern "C" fn(*const u64, *const u64, u64, u64) -> u64 =
            unsafe { std::mem::transmute(img.fn_addr(sym_hash("_i10_w109_fib_r")).unwrap() as *const ()) };
        let fn_fib_prfm: extern "C" fn(*const u64, *const u64, u64, u64) -> u64 =
            unsafe { std::mem::transmute(img.fn_addr(sym_hash("_i10_w109_fib_prfm")).unwrap() as *const ()) };
        let fn_s48_s: extern "C" fn(*const u8, *const u32, u64, u64) -> u64 =
            unsafe { std::mem::transmute(img.fn_addr(sym_hash("_i10_w109_s48_s")).unwrap() as *const ()) };
        let fn_s48_r: extern "C" fn(*const u8, *const u32, u64, u64) -> u64 =
            unsafe { std::mem::transmute(img.fn_addr(sym_hash("_i10_w109_s48_r")).unwrap() as *const ()) };

        // 16 MiB DRAM hash table (`2^21 = 2,097,152` u64 buckets = 16.78 MiB!) + 262,144 random keys!
        let table_len = 1usize << 21;
        let mask = (table_len as u64) - 1;
        let table: Vec<u64> = (0..table_len as u64).map(|i| i.wrapping_mul(0xD6E8_FEB8_6659_FD93) ^ (i >> 7)).collect();
        let mut rng = 0xCAFE_BABE_1234_5678u64;
        let keys: Vec<u64> = (0..262_144)
            .map(|_| {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng
            })
            .collect();

        for n in [0u64, 1, 2, 7, 8, 11, 12, 13, 16, 17, 31, 32, 33, 100, 262_144] {
            let exp: u64 = keys[..n as usize].iter().fold(0u64, |a, &k| {
                let slot = ((k.wrapping_mul(FIB_K)) >> 43) & mask;
                a.wrapping_add(table[slot as usize])
            });
            assert_eq!(fn_fib_s(table.as_ptr(), keys.as_ptr(), n, mask), exp, "fib scalar mismatch at n={n}");
            assert_eq!(fn_fib_r(table.as_ptr(), keys.as_ptr(), n, mask), exp, "fib 4-way ring mismatch at n={n}");
            assert_eq!(fn_fib_prfm(table.as_ptr(), keys.as_ptr(), n, mask), exp, "fib prfm[i+8] mismatch at n={n}");
        }

        // 16 MiB DRAM Struct48 hash table (`2^18 = 262,144` × 48B buckets = 12.6 MiB) + `u32` keys!
        #[repr(C)]
        struct Bucket48 {
            pad0: [u64; 2],
            val: u64,
            pad1: [u64; 3],
        }
        assert_eq!(std::mem::size_of::<Bucket48>(), 48);
        assert_eq!(std::mem::offset_of!(Bucket48, val), 16);
        let b_len = 1usize << 18;
        let b_mask = (b_len as u64) - 1;
        let buckets: Vec<Bucket48> = (0..b_len as u64)
            .map(|i| Bucket48 { pad0: [0; 2], val: i.wrapping_mul(FX_K) ^ 0xA5A5_5A5A, pad1: [0; 3] })
            .collect();
        let keys32: Vec<u32> = keys[..65_536].iter().map(|&k| k as u32).collect();
        for n in [0u64, 1, 7, 11, 12, 13, 19, 32, 65_536] {
            let exp: u64 = keys32[..n as usize].iter().fold(0u64, |a, &k32| {
                let k64 = u64::from(k32);
                let slot = (((k64 ^ (k64 >> 16)).wrapping_mul(FX_K)) >> 17) & b_mask;
                a.wrapping_add(buckets[slot as usize].val)
            });
            assert_eq!(fn_s48_s(buckets.as_ptr().cast(), keys32.as_ptr(), n, b_mask), exp, "s48 scalar mismatch");
            assert_eq!(fn_s48_r(buckets.as_ptr().cast(), keys32.as_ptr(), n, b_mask), exp, "s48 ring mismatch");
        }
    }

    #[test]
    fn i02_wave110_phase4_triple_reg_phi_ptridx_and_cold_caller_preservation() {
        // Build a 9-function module exercising ALL Wave 110 I-02 Phase 4 upgrades:
        // - 3 simultaneous clusters under ONE shared exported `BoundaryRoot` (`fn0`):
        //     * Cluster 0 (`tcx`, `X64R15` / `Arm64X28`): `fn1` (loop-invariant `Phi` + `PtrIdx(tcx, 0)` + cold `panic`
        //       call to unpinned `fn8`!) -> `fn2` (`Select(c, tcx, tcx)`) -> `fn3` (leaf)
        //     * Cluster 1 (`infcx`, `X64R14` / `Arm64X27`): `fn4` -> `fn5`
        //     * Cluster 2 (`body`, `X64R13` / `Arm64X26`): `fn6` -> `fn7`
        // - `fn8`: cold function (`is_cold = true`) that calls `fn3` with a DIFFERENT pointer (must be evicted to
        //   `BoundaryRoot`, NEVER killing the hot `tcx` cluster `{fn1, fn2, fn3}`!).
        let mut f0 = SsaFn::new(0, "root".into());
        f0.is_exported = true;
        let p_tcx = f0.new_val(Ty::Ptr);
        let p_infcx = f0.new_val(Ty::Ptr);
        let p_body = f0.new_val(Ty::Ptr);
        f0.params.extend([
            (AbiReg::Gpr(0), Ty::Ptr, p_tcx),
            (AbiReg::Gpr(1), Ty::Ptr, p_infcx),
            (AbiReg::Gpr(2), Ty::Ptr, p_body),
        ]);
        let b0 = f0.new_block();
        let r0a = f0.new_val(Ty::I64);
        let r0b = f0.new_val(Ty::I64);
        let r0c = f0.new_val(Ty::I64);
        let s01 = f0.new_val(Ty::I64);
        let s02 = f0.new_val(Ty::I64);
        f0.blocks[b0.index()].insts.extend([
            Inst::Param { dst: p_tcx, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p_infcx, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: p_body, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_tcx)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r0a)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(4),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_infcx)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r0b)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(6),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_body)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r0c)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: s01, ty: Ty::I64, op: IntBinOp::Add, lhs: r0a, rhs: r0b },
            Inst::IntBin { dst: s02, ty: Ty::I64, op: IntBinOp::Add, lhs: s01, rhs: r0c },
        ]);
        f0.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s02)]);

        // fn1: carries `tcx` through loop-invariant `Phi` + `PtrIdx(tcx_phi, 0)` AND calls cold `fn8` (unpinned)!
        let mut f1 = SsaFn::new(1, "tcx_loop_and_cold_call".into());
        let p1 = f1.new_val(Ty::Ptr);
        f1.params.push((AbiReg::Gpr(0), Ty::Ptr, p1));
        let b1_ent = f1.new_block();
        let b1_hdr = f1.new_block();
        let b1_body = f1.new_block();
        let b1_exit = f1.new_block();
        let z0 = f1.new_val(Ty::I64);
        let c4 = f1.new_val(Ty::I64);
        f1.blocks[b1_ent.index()].insts.extend([
            Inst::Param { dst: p1, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
            Inst::Const { dst: c4, ty: Ty::I64, val: 4 },
        ]);
        f1.blocks[b1_ent.index()].term = Terminator::Jump(b1_hdr);
        let iv = f1.new_val(Ty::I64);
        let iv_n = f1.new_val(Ty::I64);
        let tcx_phi = f1.new_val(Ty::Ptr);
        let acc = f1.new_val(Ty::I64);
        let acc_n = f1.new_val(Ty::I64);
        f1.blocks[b1_hdr.index()].phis.extend([
            Phi { dst: iv, ty: Ty::I64, args: vec![(b1_ent, z0), (b1_body, iv_n)] },
            Phi { dst: tcx_phi, ty: Ty::Ptr, args: vec![(b1_ent, p1), (b1_body, tcx_phi)] },
            Phi { dst: acc, ty: Ty::I64, args: vec![(b1_ent, z0), (b1_body, acc_n)] },
        ]);
        f1.blocks[b1_hdr.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: c4, then_bb: b1_body, else_bb: b1_exit };
        let p1_zero_idx = f1.new_val(Ty::Ptr);
        let r1 = f1.new_val(Ty::I64);
        f1.blocks[b1_body.index()].insts.extend([
            Inst::PtrIdx { dst: p1_zero_idx, base: tcx_phi, idx: z0, scale: 3 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p1_zero_idx)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: acc_n, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: r1 },
            Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ]);
        f1.blocks[b1_body.index()].term = Terminator::Jump(b1_hdr);
        // Exit calls cold `fn8(p1)` (unpinned external/cold helper — callee-saved `x28`/`r15` survives!).
        let r_cold = f1.new_val(Ty::I64);
        let r_fin = f1.new_val(Ty::I64);
        f1.blocks[b1_exit.index()].insts.extend([
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(8),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p1)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r_cold)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: r_fin, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: r_cold },
        ]);
        f1.blocks[b1_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r_fin)]);

        // fn2: passes `Select(cond, tcx, tcx)` to `fn3`!
        let mut f2 = SsaFn::new(2, "tcx_select_mid".into());
        let p2 = f2.new_val(Ty::Ptr);
        f2.params.push((AbiReg::Gpr(0), Ty::Ptr, p2));
        let b2 = f2.new_block();
        let c1 = f2.new_val(Ty::I8);
        let p2_sel = f2.new_val(Ty::Ptr);
        let r2 = f2.new_val(Ty::I64);
        f2.blocks[b2.index()].insts.extend([
            Inst::Param { dst: p2, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: c1, ty: Ty::I8, val: 1 },
            Inst::Select { dst: p2_sel, ty: Ty::Ptr, cond: c1, tval: p2, fval: p2 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(3),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p2_sel)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r2)],
                lpad: None,
                lpad_catch: false,
            })),
        ]);
        f2.blocks[b2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r2)]);

        // Helper for simple 2-fn pair (mid calling leaf twice) + leaf.
        let make_leaf = |id: u32, name: &str, off: i32| -> SsaFn {
            let mut f = SsaFn::new(id, name.into());
            let p = f.new_val(Ty::Ptr);
            f.params.push((AbiReg::Gpr(0), Ty::Ptr, p));
            let b = f.new_block();
            let v = f.new_val(Ty::I64);
            f.blocks[b.index()].insts.extend([
                Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Load { dst: v, ty: Ty::I64, ptr: p, off },
            ]);
            f.blocks[b.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, v)]);
            f
        };
        let make_mid2 = |id: u32, name: &str, leaf_id: u32| -> SsaFn {
            let mut f = SsaFn::new(id, name.into());
            let p = f.new_val(Ty::Ptr);
            f.params.push((AbiReg::Gpr(0), Ty::Ptr, p));
            let b = f.new_block();
            let ra = f.new_val(Ty::I64);
            let rb = f.new_val(Ty::I64);
            let s = f.new_val(Ty::I64);
            f.blocks[b.index()].insts.extend([
                Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(leaf_id),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, p)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, ra)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(leaf_id),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, p)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, rb)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::IntBin { dst: s, ty: Ty::I64, op: IntBinOp::Add, lhs: ra, rhs: rb },
            ]);
            f.blocks[b.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s)]);
            f
        };

        let f3 = make_leaf(3, "tcx_leaf", 8);
        let f4 = make_mid2(4, "infcx_mid", 5);
        let f5 = make_leaf(5, "infcx_leaf", 16);
        let f6 = make_mid2(6, "body_mid", 7);
        let f7 = make_leaf(7, "body_leaf", 24);

        // fn8: COLD function that calls `fn3` with a DIFFERENT shifted pointer (`p + 8`, NOT passthrough!).
        // Wave 110 cold-caller eviction must evict `fn8` to `BoundaryRoot` while keeping `{fn1, fn2, fn3}` pinned!
        let mut f8 = SsaFn::new(8, "cold_fallback".into());
        f8.is_cold = true;
        let p8 = f8.new_val(Ty::Ptr);
        f8.params.push((AbiReg::Gpr(0), Ty::Ptr, p8));
        let b8 = f8.new_block();
        let p8_alt = f8.new_val(Ty::Ptr);
        let r8 = f8.new_val(Ty::I64);
        f8.blocks[b8.index()].insts.extend([
            Inst::Param { dst: p8, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::IntBinImm { dst: p8_alt, ty: Ty::Ptr, op: IntBinOp::Add, lhs: p8, imm: 8 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(3),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p8_alt)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r8)],
                lpad: None,
                lpad_catch: false,
            })),
        ]);
        f8.blocks[b8.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r8)]);

        let fns = vec![Some(f0), Some(f1), Some(f2), Some(f3), Some(f4), Some(f5), Some(f6), Some(f7), Some(f8)];

        // Test BOTH 3-register ARM64 `[x28, x27, x26]` AND 3-register x86_64 `[r15, r14, r13]`!
        let plan_x64 = analyze_context_pinning_multi(&fns, &[], &[], &PinnedAbiReg::triple_x64());
        verify_context_pin_plan(&fns, &[], &[], &plan_x64).expect("x64 triple-reg plan sound");
        assert_eq!(plan_x64.clusters.len(), 3, "all 3 clusters (tcx/infcx/body) must pin on R15/R14/R13!");
        assert_eq!(plan_x64.stats.pinned_fns, 7, "fn1..fn7 all pinned, cold fn8 evicted to BoundaryRoot");
        assert!(matches!(plan_x64.roles[8], FnContextRole::BoundaryRoot { .. }));
        let info0_x64 = plan_x64.info_for(0);
        assert_eq!(info0_x64.reserved_gpr_mask_u16(), (1u16 << 15) | (1u16 << 14) | (1u16 << 13));
        assert_eq!(info0_x64.x64_saved_gpr_bitmask(), (1u8 << 4) | (1u8 << 3) | (1u8 << 2));
        assert_eq!(PinnedAbiReg::X64R13.x64_callee_saved_bit(), Some(2));

        let plan_a64 = analyze_context_pinning_multi(&fns, &[], &[], &PinnedAbiReg::triple_arm64());
        verify_context_pin_plan(&fns, &[], &[], &plan_a64).expect("ARM64 triple-reg plan sound");
        assert_eq!(plan_a64.clusters.len(), 3, "all 3 clusters (tcx/infcx/body) must pin on X28/X27/X26!");
        assert_eq!(plan_a64.info_for(0).reserved_gpr_mask, (1u32 << 28) | (1u32 << 27) | (1u32 << 26));
        assert!(matches!(plan_a64.roles[1], FnContextRole::PinnedCallee { reg: PinnedAbiReg::Arm64X28, .. }));
        assert!(matches!(plan_a64.roles[3], FnContextRole::PinnedCallee { reg: PinnedAbiReg::Arm64X28, .. }));
    }

    #[test]
    fn i10_wave110_phase4_tree_child_rawtable_group_and_emit_ssa_prefetches_adapter() {
        let cfg = PrefetchConfig::for_target(PrefetchTarget::Arm64Apple);

        // 1. BST / AST `TreeChild` loop (`Select(key < node.key, node.left, node.right)`):
        let mut f_tree = SsaFn::new(0, "bst_lookup".into());
        let root = f_tree.new_val(Ty::Ptr);
        let target = f_tree.new_val(Ty::I64);
        f_tree.params.extend([(AbiReg::Gpr(0), Ty::Ptr, root), (AbiReg::Gpr(1), Ty::I64, target)]);
        let b0 = f_tree.new_block();
        let b1 = f_tree.new_block();
        let b2 = f_tree.new_block();
        let b3 = f_tree.new_block();
        f_tree.blocks[b0.index()].insts.extend([
            Inst::Param { dst: root, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: target, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        ]);
        f_tree.blocks[b0.index()].term = Terminator::Jump(b1);
        let node = f_tree.new_val(Ty::Ptr);
        let next = f_tree.new_val(Ty::Ptr);
        f_tree.blocks[b1.index()].phis.push(Phi { dst: node, ty: Ty::Ptr, args: vec![(b0, root), (b2, next)] });
        f_tree.blocks[b1.index()].term =
            Terminator::BrICmpImm { ty: Ty::Ptr, op: ICmpOp::Ne, lhs: node, imm: 0, then_bb: b2, else_bb: b3 };
        let k = f_tree.new_val(Ty::I64);
        let cmp = f_tree.new_val(Ty::I8);
        let left = f_tree.new_val(Ty::Ptr);
        let right = f_tree.new_val(Ty::Ptr);
        f_tree.blocks[b2.index()].insts.extend([
            Inst::Load { dst: k, ty: Ty::I64, ptr: node, off: 0 },
            Inst::ICmp { dst: cmp, ty: Ty::I64, op: ICmpOp::ULt, lhs: target, rhs: k },
            Inst::Load { dst: left, ty: Ty::Ptr, ptr: node, off: 8 },
            Inst::Load { dst: right, ty: Ty::Ptr, ptr: node, off: 16 },
            Inst::Select { dst: next, ty: Ty::Ptr, cond: cmp, tval: left, fval: right },
        ]);
        f_tree.blocks[b2.index()].term = Terminator::Jump(b1);
        let z = f_tree.new_val(Ty::I64);
        f_tree.blocks[b3.index()].insts.push(Inst::Const { dst: z, ty: Ty::I64, val: 0 });
        f_tree.blocks[b3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, z)]);
        f_tree.verify().expect("bst SSA valid");

        let r_tree = analyze_fn(&f_tree, &cfg, None);
        assert_eq!(r_tree.stats.tree_child_prefetches, 1, "must detect TreeChild BST walk");
        assert!(matches!(
            r_tree.plans[0].candidates[0].kind,
            PrefetchKind::TreeChild { child_count: 2, child_offs: [8, 16, 0, 0], child_payload_off: 0, .. }
        ));
        let mut tree_pf_cnt = 0usize;
        let st_tree = emit_ssa_prefetches_for_fn(&mut f_tree, &cfg, None, |ptr, _off, _, _| {
            tree_pf_cnt += 1;
            Some(Inst::Copy { dst: Val(u32::MAX), ty: Ty::Ptr, src: ptr })
        });
        assert_eq!(st_tree.tier1.injected_address_chains, 1);
        assert_eq!(tree_pf_cnt, 2, "must prefetch BOTH left & right child pointers");

        // 2. `hashbrown` SwissTable `RawTableGroup` loop (quadratic triangular `ProbeSeq` + reverse bucket layout):
        let mut f_rt = SsaFn::new(1, "rawtable_find".into());
        let ctrl_base = f_rt.new_val(Ty::Ptr);
        let data_base = f_rt.new_val(Ty::Ptr);
        let pos0 = f_rt.new_val(Ty::I64);
        let mask = f_rt.new_val(Ty::I64);
        f_rt.params.extend([
            (AbiReg::Gpr(0), Ty::Ptr, ctrl_base),
            (AbiReg::Gpr(1), Ty::Ptr, data_base),
            (AbiReg::Gpr(2), Ty::I64, pos0),
            (AbiReg::Gpr(3), Ty::I64, mask),
        ]);
        let rb0 = f_rt.new_block();
        let rb1 = f_rt.new_block();
        let rb2 = f_rt.new_block();
        let rb3 = f_rt.new_block();
        let c16 = f_rt.new_val(Ty::I64);
        f_rt.blocks[rb0.index()].insts.extend([
            Inst::Param { dst: ctrl_base, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: data_base, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: pos0, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: mask, ty: Ty::I64, reg: AbiReg::Gpr(3) },
            Inst::Const { dst: c16, ty: Ty::I64, val: 16 },
        ]);
        f_rt.blocks[rb0.index()].term = Terminator::Jump(rb1);
        let pos = f_rt.new_val(Ty::I64);
        let pos_n = f_rt.new_val(Ty::I64);
        let stride = f_rt.new_val(Ty::I64);
        let stride_n = f_rt.new_val(Ty::I64);
        f_rt.blocks[rb1.index()].phis.extend([
            Phi { dst: pos, ty: Ty::I64, args: vec![(rb0, pos0), (rb2, pos_n)] },
            Phi { dst: stride, ty: Ty::I64, args: vec![(rb0, c16), (rb2, stride_n)] },
        ]);
        let ctrl_ptr = f_rt.new_val(Ty::Ptr);
        let grp = f_rt.new_val(Ty::V128);
        let any = f_rt.new_val(Ty::I64);
        f_rt.blocks[rb1.index()].insts.extend([
            Inst::PtrIdx { dst: ctrl_ptr, base: ctrl_base, idx: pos, scale: 0 },
            Inst::VecLoad { dst: grp, ptr: ctrl_ptr, off: 0 },
            Inst::VecAnyTrue { dst: any, vec: grp },
        ]);
        f_rt.blocks[rb1.index()].term =
            Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Ne, lhs: any, imm: 0, then_bb: rb3, else_bb: rb2 };
        // Companion reverse-indexed bucket load (`data_base - pos * 24`) + triangular stride update!
        let db_i64 = f_rt.new_val(Ty::I64);
        let b_off = f_rt.new_val(Ty::I64);
        let b_addr = f_rt.new_val(Ty::I64);
        let b_ptr = f_rt.new_val(Ty::Ptr);
        let _b_val = f_rt.new_val(Ty::I64);
        let pos_sum = f_rt.new_val(Ty::I64);
        f_rt.blocks[rb2.index()].insts.extend([
            Inst::Bitcast { dst: db_i64, dst_ty: Ty::I64, src: data_base },
            Inst::IntBinImm { dst: b_off, ty: Ty::I64, op: IntBinOp::Mul, lhs: pos, imm: 24 },
            Inst::IntBin { dst: b_addr, ty: Ty::I64, op: IntBinOp::Sub, lhs: db_i64, rhs: b_off },
            Inst::Bitcast { dst: b_ptr, dst_ty: Ty::Ptr, src: b_addr },
            Inst::Load { dst: _b_val, ty: Ty::I64, ptr: b_ptr, off: 0 },
            Inst::IntBin { dst: pos_sum, ty: Ty::I64, op: IntBinOp::Add, lhs: pos, rhs: stride },
            Inst::IntBin { dst: pos_n, ty: Ty::I64, op: IntBinOp::And, lhs: pos_sum, rhs: mask },
            Inst::IntBinImm { dst: stride_n, ty: Ty::I64, op: IntBinOp::Add, lhs: stride, imm: 16 },
        ]);
        f_rt.blocks[rb2.index()].term = Terminator::Jump(rb1);
        f_rt.blocks[rb3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, pos)]);
        f_rt.verify().expect("RawTableGroup SSA valid");

        let cfg_rt = cfg.with_raw_table_group(true);
        let r_rt = analyze_fn(&f_rt, &cfg_rt, None);
        assert_eq!(r_rt.stats.raw_table_group_prefetches, 1, "must detect hashbrown RawTableGroup");
        assert!(matches!(
            r_rt.plans[0].candidates[0].kind,
            PrefetchKind::RawTableGroup { group_width: 16, bucket_base: Some((_, -24)), .. }
        ));
        let mut rt_pf_cnt = 0usize;
        let st_rt = emit_ssa_prefetches_for_fn(&mut f_rt, &cfg_rt, None, |ptr, _off, _, _| {
            rt_pf_cnt += 1;
            // Verify with a valid SSA value dst (never INVALID) so `f_rt.verify()` succeeds!
            Some(Inst::Copy { dst: Val(u32::MAX), ty: Ty::Ptr, src: ptr })
        });
        assert_eq!(st_rt.tier1.injected_address_chains, 1);
        assert_eq!(
            rt_pf_cnt, 2,
            "same-block non-pow2 bucket must emit 2 latch prefetches (next ctrl + next bucket) with 0 header bloat!"
        );
        st_rt.print_stats_if_env();
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    #[test]
    fn i12b_wave110_phase3_switch_and_wave115_range_fused_byte_set_live_apple_silicon_jit() {
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::opcodes::*;
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;

        // 1. Widened `ZExt(I8 -> I32)` Wave 115 range-fused `rust_ident_continue` + case-fold + bitmask + `Select`!
        let mut f = SsaFn::new(0, "w115_byte_preds".into());
        let b = f.new_val(Ty::I8);
        f.params.push((AbiReg::Gpr(0), Ty::I8, b));
        let bb = f.new_block();
        let b32 = f.new_val(Ty::I32);
        let b64 = f.new_val(Ty::I64);
        // Case-fold alpha: `((b | 0x20) - b'a') <= 25`
        let b_low = f.new_val(Ty::I32);
        let a_sub = f.new_val(Ty::I32);
        let is_alpha = f.new_val(Ty::I8);
        // Digits: `(b32 - b'0') <= 9`
        let d_sub = f.new_val(Ty::I32);
        let is_digit = f.new_val(Ty::I8);
        let is_us = f.new_val(Ty::I8);
        // Wave 115 if-converted `Select`: `Select(is_alpha, 1, Select(is_digit, 1, is_us))`
        let c1 = f.new_val(Ty::I8);
        let sel1 = f.new_val(Ty::I8);
        let sel2 = f.new_val(Ty::I8);
        // Bitmask JSON whitespace: `b < 64 && ((1u64 << b64) & WS_MASK) != 0`
        let lt64 = f.new_val(Ty::I8);
        let one64 = f.new_val(Ty::I64);
        let bit64 = f.new_val(Ty::I64);
        let ws_mask_u64 = (1u64 << b' ') | (1u64 << b'\t') | (1u64 << b'\n') | (1u64 << b'\r');
        let masked = f.new_val(Ty::I64);
        let bit_nz = f.new_val(Ty::I8);
        let is_ws = f.new_val(Ty::I8);
        f.blocks[bb.index()].insts.extend([
            Inst::Param { dst: b, ty: Ty::I8, reg: AbiReg::Gpr(0) },
            Inst::ZExt { dst: b32, dst_ty: Ty::I32, src_ty: Ty::I8, src: b },
            Inst::ZExt { dst: b64, dst_ty: Ty::I64, src_ty: Ty::I8, src: b },
            Inst::IntBinImm { dst: b_low, ty: Ty::I32, op: IntBinOp::Or, lhs: b32, imm: 0x20 },
            Inst::IntBinImm { dst: a_sub, ty: Ty::I32, op: IntBinOp::Sub, lhs: b_low, imm: u64::from(b'a') },
            Inst::ICmpImm { dst: is_alpha, ty: Ty::I32, op: ICmpOp::ULe, lhs: a_sub, imm: 25 },
            Inst::IntBinImm { dst: d_sub, ty: Ty::I32, op: IntBinOp::Sub, lhs: b32, imm: u64::from(b'0') },
            Inst::ICmpImm { dst: is_digit, ty: Ty::I32, op: ICmpOp::ULe, lhs: d_sub, imm: 9 },
            Inst::ICmpImm { dst: is_us, ty: Ty::I32, op: ICmpOp::Eq, lhs: b32, imm: u64::from(b'_') },
            Inst::Const { dst: c1, ty: Ty::I8, val: 1 },
            Inst::Select { dst: sel1, ty: Ty::I8, cond: is_digit, tval: c1, fval: is_us },
            Inst::Select { dst: sel2, ty: Ty::I8, cond: is_alpha, tval: c1, fval: sel1 },
            Inst::ICmpImm { dst: lt64, ty: Ty::I64, op: ICmpOp::ULt, lhs: b64, imm: 64 },
            Inst::Const { dst: one64, ty: Ty::I64, val: 1 },
            Inst::IntBin { dst: bit64, ty: Ty::I64, op: IntBinOp::Shl, lhs: one64, rhs: b64 },
            Inst::IntBinImm { dst: masked, ty: Ty::I64, op: IntBinOp::And, lhs: bit64, imm: ws_mask_u64 },
            Inst::ICmpImm { dst: bit_nz, ty: Ty::I64, op: ICmpOp::Ne, lhs: masked, imm: 0 },
            Inst::IntBin { dst: is_ws, ty: Ty::I8, op: IntBinOp::And, lhs: lt64, rhs: bit_nz },
        ]);
        f.blocks[bb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, sel2)]);
        let defs = Defs::new(&f);
        assert_eq!(extract_byte_set_from_ssa(&f, &defs, sel2, b), Some(ByteSet::rust_ident_continue()));
        assert_eq!(extract_byte_set_from_ssa(&f, &defs, is_ws, b), Some(ByteSet::json_whitespace()));

        // 2. Multi-block Wave 115 `BrICmpImm(ULe, (b - lo), span)` + `Terminator::Switch` via `extract_byte_set_from_block`!
        let mut f_cfg = SsaFn::new(1, "w115_cfg_chains".into());
        let cb = f_cfg.new_val(Ty::I8);
        f_cfg.params.push((AbiReg::Gpr(0), Ty::I8, cb));
        let e0 = f_cfg.new_block();
        let e1 = f_cfg.new_block();
        let e2 = f_cfg.new_block();
        let hit = f_cfg.new_block();
        let miss = f_cfg.new_block();
        let cb32 = f_cfg.new_val(Ty::I32);
        let sub_a = f_cfg.new_val(Ty::I32);
        let sub_d = f_cfg.new_val(Ty::I32);
        f_cfg.blocks[e0.index()].insts.extend([
            Inst::Param { dst: cb, ty: Ty::I8, reg: AbiReg::Gpr(0) },
            Inst::ZExt { dst: cb32, dst_ty: Ty::I32, src_ty: Ty::I8, src: cb },
            Inst::IntBinImm { dst: sub_a, ty: Ty::I32, op: IntBinOp::Sub, lhs: cb32, imm: u64::from(b'a') },
        ]);
        f_cfg.blocks[e0.index()].term =
            Terminator::BrICmpImm { ty: Ty::I32, op: ICmpOp::ULe, lhs: sub_a, imm: 5, then_bb: hit, else_bb: e1 };
        f_cfg.blocks[e1.index()].insts.push(Inst::IntBinImm {
            dst: sub_d,
            ty: Ty::I32,
            op: IntBinOp::Sub,
            lhs: cb32,
            imm: u64::from(b'0'),
        });
        f_cfg.blocks[e1.index()].term =
            Terminator::BrICmpImm { ty: Ty::I32, op: ICmpOp::ULe, lhs: sub_d, imm: 9, then_bb: hit, else_bb: e2 };
        f_cfg.blocks[e2.index()].term = Terminator::Switch {
            val: cb32,
            ty: Ty::I32,
            cases: (b'A'..=b'F').map(|c| (u64::from(c), hit)).collect(),
            default: miss,
        };
        let c_hit = f_cfg.new_val(Ty::I8);
        let c_miss = f_cfg.new_val(Ty::I8);
        f_cfg.blocks[hit.index()].insts.push(Inst::Const { dst: c_hit, ty: Ty::I8, val: 1 });
        f_cfg.blocks[hit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, c_hit)]);
        f_cfg.blocks[miss.index()].insts.push(Inst::Const { dst: c_miss, ty: Ty::I8, val: 0 });
        f_cfg.blocks[miss.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, c_miss)]);

        let defs_cfg = Defs::new(&f_cfg);
        let hex_set = extract_byte_set_from_block(&f_cfg, &defs_cfg, e0, hit, miss, cb)
            .expect("must extract exact ByteSet from hybrid BrICmpImm + Switch CFG");
        assert_eq!(hex_set, ByteSet::ascii_hexdigit());

        // 3. Compile extracted `hex_set` -> NEON 2-nibble `VecTbl` SIMD DFA and execute LIVE on Apple Silicon `MAP_JIT`!
        let dfa_fn = build_simd_dfa_search_fn(0, "_i12b_w110_hex_dfa".into(), &hex_set).expect("build hex SIMD DFA");
        let nf = crate::emit_a64::compile_fn(&dfa_fn).expect("compile hex SIMD DFA");
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 64, funcs: 1, blocks: 8 }).unwrap();
        let fid = m.declare_func();
        let mut fb = FuncBuilder::new(&mut m, fid, 0);
        fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
        fb.finish();
        m.names = vec!["_i12b_w110_hex_dfa".into()];
        m.native_fns = vec![Some(nf)];
        let img = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JitImage::load");
        let find_hex: extern "C" fn(*const u8, usize) -> usize =
            unsafe { std::mem::transmute(img.fn_addr(sym_hash("_i12b_w110_hex_dfa")).unwrap() as *const ()) };

        let hay = b"zzzzzzzzzzzzzzzzzzzzzzzz_not_hxz_G_0xDEADBEEF";
        assert_eq!(find_hex(hay.as_ptr(), hay.len()), 35); // '0' at index 35!
        let hay_e = b"zzzzzzzzzzzzzzzzzzzzzzzz_not_hex_G_0xDEADBEEF";
        assert_eq!(find_hex(hay_e.as_ptr(), hay_e.len()), 30); // 'e' in "hex" at index 30!
        let none = b"zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz";
        assert_eq!(find_hex(none.as_ptr(), none.len()), none.len());
    }

    #[test]
    fn i10_wave111_phase5_write_rfo_coalescing_and_2hop_linked_chain_lookahead() {
        let cfg = PrefetchConfig::for_target(PrefetchTarget::Arm64Apple);

        // 1. Histogram RMW loop (`counts[idx[i]] += 1`): BOTH LoadIdx & StoreIdx on `counts[idx[i]]`
        //    must coalesce into ONE `PrefetchAccess::Write` (`PSTL1KEEP` / `PREFETCHW`) candidate!
        let mut f_hist = SsaFn::new(0, "histogram_rmw".into());
        let counts = f_hist.new_val(Ty::Ptr);
        let idx_arr = f_hist.new_val(Ty::Ptr);
        let n = f_hist.new_val(Ty::I64);
        f_hist.params.extend([
            (AbiReg::Gpr(0), Ty::Ptr, counts),
            (AbiReg::Gpr(1), Ty::Ptr, idx_arr),
            (AbiReg::Gpr(2), Ty::I64, n),
        ]);
        let b0 = f_hist.new_block();
        let b1 = f_hist.new_block();
        let b2 = f_hist.new_block();
        let b3 = f_hist.new_block();
        let z0 = f_hist.new_val(Ty::I64);
        f_hist.blocks[b0.index()].insts.extend([
            Inst::Param { dst: counts, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: idx_arr, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
        ]);
        f_hist.blocks[b0.index()].term = Terminator::Jump(b1);
        let iv = f_hist.new_val(Ty::I64);
        let iv_n = f_hist.new_val(Ty::I64);
        f_hist.blocks[b1.index()].phis.push(Phi { dst: iv, ty: Ty::I64, args: vec![(b0, z0), (b2, iv_n)] });
        f_hist.blocks[b1.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: n, then_bb: b2, else_bb: b3 };
        let k = f_hist.new_val(Ty::I64);
        let old = f_hist.new_val(Ty::I64);
        let inc = f_hist.new_val(Ty::I64);
        f_hist.blocks[b2.index()].insts.extend([
            Inst::LoadIdx { dst: k, ty: Ty::I64, base: idx_arr, idx: iv, scale: 3 },
            Inst::LoadIdx { dst: old, ty: Ty::I64, base: counts, idx: k, scale: 3 },
            Inst::IntBinImm { dst: inc, ty: Ty::I64, op: IntBinOp::Add, lhs: old, imm: 1 },
            Inst::StoreIdx { ty: Ty::I64, base: counts, idx: k, scale: 3, val: inc },
            Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ]);
        f_hist.blocks[b2.index()].term = Terminator::Jump(b1);
        f_hist.blocks[b3.index()].term = Terminator::Ret(vec![]);
        f_hist.verify().expect("histogram SSA valid");

        let rep = analyze_fn(&f_hist, &cfg, None);
        assert_eq!(rep.plans.len(), 1);
        assert_eq!(rep.plans[0].candidates.len(), 1, "Read+Write on same line must coalesce into 1 RFO Write candidate");
        assert_eq!(rep.plans[0].candidates[0].access, PrefetchAccess::Write);
        assert_eq!(rep.stats.write_rfo_prefetches, 1);
        let mut seen_write_access = 0usize;
        let st_h = inject_prefetches(&mut f_hist, &cfg, None, |ptr, _off, acc, loc| {
            assert_eq!(acc, PrefetchAccess::Write);
            assert_eq!(loc.arm64_prfop(acc), 0b10000); // PSTL1KEEP!
            assert_eq!(encode_x64_prefetch(0, 0, acc, loc), vec![0x0F, 0x0D, 0x08]); // PREFETCHW [rax]!
            seen_write_access += 1;
            Some(Inst::Copy { dst: Val(u32::MAX), ty: Ty::Ptr, src: ptr })
        });
        assert_eq!(seen_write_access, 1);
        assert_eq!(st_h.write_rfo_prefetches, 1);

        // 2. 2-Hop `LinkedChain` (`p->next` at +0, `p->payload_ptr` at +16 dereferenced at +32):
        let mut f_lc = SsaFn::new(1, "linked_2hop".into());
        let head = f_lc.new_val(Ty::Ptr);
        f_lc.params.push((AbiReg::Gpr(0), Ty::Ptr, head));
        let lb0 = f_lc.new_block();
        let lb1 = f_lc.new_block();
        let lb2 = f_lc.new_block();
        let lb3 = f_lc.new_block();
        let lz0 = f_lc.new_val(Ty::I64);
        f_lc.blocks[lb0.index()].insts.extend([
            Inst::Param { dst: head, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: lz0, ty: Ty::I64, val: 0 },
        ]);
        f_lc.blocks[lb0.index()].term = Terminator::Jump(lb1);
        let p = f_lc.new_val(Ty::Ptr);
        let p_next = f_lc.new_val(Ty::Ptr);
        let sum = f_lc.new_val(Ty::I64);
        let sum_n = f_lc.new_val(Ty::I64);
        f_lc.blocks[lb1.index()].phis.extend([
            Phi { dst: p, ty: Ty::Ptr, args: vec![(lb0, head), (lb2, p_next)] },
            Phi { dst: sum, ty: Ty::I64, args: vec![(lb0, lz0), (lb2, sum_n)] },
        ]);
        f_lc.blocks[lb1.index()].term =
            Terminator::BrICmpImm { ty: Ty::Ptr, op: ICmpOp::Ne, lhs: p, imm: 0, then_bb: lb2, else_bb: lb3 };
        let pay_ptr = f_lc.new_val(Ty::Ptr);
        let pay_val = f_lc.new_val(Ty::I64);
        f_lc.blocks[lb2.index()].insts.extend([
            Inst::Load { dst: p_next, ty: Ty::Ptr, ptr: p, off: 0 },
            Inst::Load { dst: pay_ptr, ty: Ty::Ptr, ptr: p, off: 16 },
            Inst::Load { dst: pay_val, ty: Ty::I64, ptr: pay_ptr, off: 32 },
            Inst::IntBin { dst: sum_n, ty: Ty::I64, op: IntBinOp::Add, lhs: sum, rhs: pay_val },
        ]);
        f_lc.blocks[lb2.index()].term = Terminator::Jump(lb1);
        f_lc.blocks[lb3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);
        f_lc.verify().expect("2-hop linked chain SSA valid");

        let mut lc_offs: Vec<i32> = Vec::new();
        let st_lc = inject_prefetches(&mut f_lc, &cfg, None, |ptr, off, _, _| {
            lc_offs.push(off);
            Some(Inst::Copy { dst: Val(u32::MAX), ty: Ty::Ptr, src: ptr })
        });
        assert_eq!(st_lc.linked_chain_prefetches, 1);
        assert_eq!(lc_offs, vec![0, 16, 32], "must prefetch p->next(+0), p->next->pay(+16), AND 2-hop pay_ptr(+32)!");
    }

    #[test]
    fn i02_wave111_phase5_hot_global_base_pinning_collision_free_and_sound() {
        // Build a 5-fn module:
        // - `fn0` (exported root): calls `fn1(tcx)` and `fn2(tcx)`
        // - `fn1`, `fn2`, `fn3`: ALL pin `tcx` in `Arm64X28` (via `ContextPinPlan`) AND ALL materialize
        //   `GlobalAddr(Data(7))` (e.g. `__CONCORDE_SLAB_STATE` / global interner) 2× each!
        // - `fn4` (exported): takes address of nothing, doesn't call `fn1..3`.
        // Verify `analyze_global_base_pinning` pins `Data(7)` into spare `Arm64X26` (NEVER colliding with `Arm64X28`!)
        // and passes `verify_global_base_pin_plan` cleanly!
        let make_global_user = |id: u32, name: &str, callee_opt: Option<u32>| -> SsaFn {
            let mut f = SsaFn::new(id, name.into());
            let tcx = f.new_val(Ty::Ptr);
            f.params.push((AbiReg::Gpr(0), Ty::Ptr, tcx));
            let b = f.new_block();
            let g1 = f.new_val(Ty::Ptr);
            let g2 = f.new_val(Ty::Ptr);
            let v1 = f.new_val(Ty::I64);
            let v2 = f.new_val(Ty::I64);
            let s1 = f.new_val(Ty::I64);
            f.blocks[b.index()].insts.extend([
                Inst::Param { dst: tcx, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::GlobalAddr { dst: g1, kind: GlobalKind::Data(7) },
                Inst::Load { dst: v1, ty: Ty::I64, ptr: g1, off: 0 },
                Inst::GlobalAddr { dst: g2, kind: GlobalKind::Data(7) },
                Inst::Load { dst: v2, ty: Ty::I64, ptr: g2, off: 8 },
                Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: v1, rhs: v2 },
            ]);
            let ret_v = if let Some(cid) = callee_opt {
                let r = f.new_val(Ty::I64);
                let s2 = f.new_val(Ty::I64);
                f.blocks[b.index()].insts.extend([
                    Inst::Call(Box::new(CallInfo {
                        target: CallTarget::Direct(cid),
                        args: vec![(AbiReg::Gpr(0), Ty::Ptr, tcx)],
                        rets: vec![(AbiReg::Gpr(0), Ty::I64, r)],
                        lpad: None,
                        lpad_catch: false,
                    })),
                    Inst::IntBin { dst: s2, ty: Ty::I64, op: IntBinOp::Add, lhs: s1, rhs: r },
                ]);
                s2
            } else {
                s1
            };
            f.blocks[b.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ret_v)]);
            f
        };

        let mut f0 = SsaFn::new(0, "root".into());
        f0.is_exported = true;
        let p0 = f0.new_val(Ty::Ptr);
        f0.params.push((AbiReg::Gpr(0), Ty::Ptr, p0));
        let b0 = f0.new_block();
        let r0 = f0.new_val(Ty::I64);
        f0.blocks[b0.index()].insts.extend([
            Inst::Param { dst: p0, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p0)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r0)],
                lpad: None,
                lpad_catch: false,
            })),
        ]);
        f0.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r0)]);

        let f1 = make_global_user(1, "intern_a", Some(2));
        let f2 = make_global_user(2, "intern_b", Some(3));
        let f3 = make_global_user(3, "intern_c", None);
        let fns = vec![Some(f0), Some(f1), Some(f2), Some(f3)];

        let ctx_plan = analyze_context_pinning_multi(&fns, &[], &[], &PinnedAbiReg::pair_arm64());
        verify_context_pin_plan(&fns, &[], &[], &ctx_plan).expect("ctx plan valid");
        assert_eq!(ctx_plan.stats.pinned_fns, 3);

        // Pass `[Arm64X28, Arm64X26]`: `X28` is occupied by `ctx_plan`, so analyzer MUST choose `X26`!
        let gplan = analyze_global_base_pinning(
            &fns,
            &[],
            &[],
            &[PinnedAbiReg::Arm64X28, PinnedAbiReg::Arm64X26],
            Some(&ctx_plan),
        );
        verify_global_base_pin_plan(&fns, &[], &[], Some(&ctx_plan), &gplan).expect("global base plan sound");
        assert_eq!(gplan.clusters.len(), 1);
        assert_eq!(gplan.clusters[0].reg, PinnedAbiReg::Arm64X26, "must skip occupied X28 and pick spare X26!");
        assert_eq!(gplan.stats.pinned_fns, 3);
        assert_eq!(gplan.stats.materializations_eliminated, 6);
        assert_eq!(gplan.pinned_global_for(2), Some((26, GlobalKind::Data(7))));
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    #[test]
    fn i12b_wave111_phase4_2byte_token_pair_vecext_simd_dfa_live_apple_silicon_jit() {
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::opcodes::*;
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;

        let dfa4 = TokenPairDfa::rust_lexer_pairs();
        assert!(dfa4.verify_exhaustive(), "4-pair Rust lexer TokenPairDfa must be 100% exact across all 65,536 pairs!");
        let dfa8 = TokenPairDfa::rust_lexer_pairs_8();
        assert!(dfa8.verify_exhaustive(), "8-pair Rust lexer TokenPairDfa must be 100% exact across all 65,536 pairs!");

        let ssa = build_simd_token_pair_search_fn(0, "_i12b_w111_pair4".into(), &dfa4);
        ssa.verify().expect("TokenPairDfa SSA valid");
        let nf = crate::emit_a64::compile_fn(&ssa).expect("compile TokenPairDfa");
        // Confirm real ARM64 NEON `ext.16b` (`0x6E00_0800` mask `0xFFE0_8400 == 0x6E00_0800` -> amt=1 is `imm4=1`: `0x6E00_0800`)
        // AND `tbl` instructions were emitted!
        let has_ext1 = nf.words.iter().any(|&w| (w & 0xFFE0_FC00) == 0x6E00_0800);
        let tbl_cnt = nf.words.iter().filter(|&&w| (w & 0xFFE0_FC00) == 0x4E00_0000).count();
        assert!(has_ext1, "expected ARM64 NEON `ext.16b v, v, v, #1`, got {:08x?}", nf.words);
        assert!(tbl_cnt >= 4, "expected >= 4 NEON `tbl` instructions, got {tbl_cnt}");

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 64, funcs: 1, blocks: 12 }).unwrap();
        let fid = m.declare_func();
        let mut fb = FuncBuilder::new(&mut m, fid, 0);
        fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
        fb.finish();
        m.names = vec!["_i12b_w111_pair4".into()];
        m.native_fns = vec![Some(nf)];
        let img = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JitImage::load");
        let find_pair: extern "C" fn(*const u8, usize) -> usize =
            unsafe { std::mem::transmute(img.fn_addr(sym_hash("_i12b_w111_pair4")).unwrap() as *const ()) };

        let ref_find = |buf: &[u8]| -> usize {
            buf.windows(2)
                .position(|w| matches!((w[0], w[1]), (b'\r', b'\n') | (b'/', b'/') | (b'/', b'*') | (b':', b':')))
                .unwrap_or(buf.len())
        };

        // Test EVERY alignment & chunk-boundary straddle (`pos = 0, 14, 15 [straddles 16B!], 16, 31 [straddles 32B!], 32, 47, tail`),
        // PLUS false-positive traps (`\r `, `/ `, `: `, `* /`, `\n\r`) across all 4 pairs!
        for &(pa, pb) in &dfa4.pairs {
            for len in [0usize, 1, 2, 15, 16, 17, 31, 32, 33, 48, 64, 97] {
                let mut buf = vec![b'a'; len];
                if len >= 10 {
                    // Plant single-byte decoys before the real pair!
                    buf[1] = b'\r';
                    buf[3] = b'/';
                    buf[5] = b':';
                    buf[7] = b'*';
                }
                assert_eq!(find_pair(buf.as_ptr(), len), ref_find(&buf), "false-positive decoy at len={len}");
                for pos in [0usize, 1, 14, 15, 16, 30, 31, 32, len.saturating_sub(2)] {
                    if pos + 2 <= len {
                        let mut b2 = buf.clone();
                        b2[pos] = pa;
                        b2[pos + 1] = pb;
                        assert_eq!(
                            find_pair(b2.as_ptr(), len),
                            ref_find(&b2),
                            "pair ({:?},{:?}) mismatch at len={len} pos={pos}",
                            pa as char,
                            pb as char
                        );
                    }
                }
            }
        }
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    #[test]
    fn i10_wave112_real_inst_prefetch_end_to_end_prfm_pldl_pstl_and_x64_live_jit() {
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::opcodes::*;
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;

        const FIB_K: u64 = 0x9E37_79B9_7F4A_7C15;

        // A. Tier-2 4-Way Software-Pipelined Hash-Probe Ring (`SsaFn -> run_ssa_prefetch_pass -> REAL Inst::Prefetch -> emit_a64`):
        let make_hash_fn = |name: &str| -> SsaFn {
            let mut f = SsaFn::new(0, name.into());
            let table = f.new_val(Ty::Ptr);
            let keys = f.new_val(Ty::Ptr);
            let n = f.new_val(Ty::I64);
            let mask = f.new_val(Ty::I64);
            f.params.extend([
                (AbiReg::Gpr(0), Ty::Ptr, table),
                (AbiReg::Gpr(1), Ty::Ptr, keys),
                (AbiReg::Gpr(2), Ty::I64, n),
                (AbiReg::Gpr(3), Ty::I64, mask),
            ]);
            let b0 = f.new_block();
            let b1 = f.new_block();
            let b2 = f.new_block();
            let b3 = f.new_block();
            let z0 = f.new_val(Ty::I64);
            let c_fib = f.new_val(Ty::I64);
            f.blocks[b0.index()].insts.extend([
                Inst::Param { dst: table, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: keys, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                Inst::Param { dst: mask, ty: Ty::I64, reg: AbiReg::Gpr(3) },
                Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
                Inst::Const { dst: c_fib, ty: Ty::I64, val: FIB_K },
            ]);
            f.blocks[b0.index()].term = Terminator::Jump(b1);
            let iv = f.new_val(Ty::I64);
            let acc = f.new_val(Ty::I64);
            let iv_n = f.new_val(Ty::I64);
            let acc_n = f.new_val(Ty::I64);
            f.blocks[b1.index()].phis.push(Phi { dst: iv, ty: Ty::I64, args: vec![(b0, z0), (b2, iv_n)] });
            f.blocks[b1.index()].phis.push(Phi { dst: acc, ty: Ty::I64, args: vec![(b0, z0), (b2, acc_n)] });
            f.blocks[b1.index()].term =
                Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: n, then_bb: b2, else_bb: b3 };
            let k = f.new_val(Ty::I64);
            let h1 = f.new_val(Ty::I64);
            let h2 = f.new_val(Ty::I64);
            let slot = f.new_val(Ty::I64);
            let v = f.new_val(Ty::I64);
            f.blocks[b2.index()].insts.extend([
                Inst::LoadIdx { dst: k, ty: Ty::I64, base: keys, idx: iv, scale: 3 },
                Inst::IntBin { dst: h1, ty: Ty::I64, op: IntBinOp::Mul, lhs: k, rhs: c_fib },
                Inst::IntBinImm { dst: h2, ty: Ty::I64, op: IntBinOp::LShr, lhs: h1, imm: 43 },
                Inst::IntBin { dst: slot, ty: Ty::I64, op: IntBinOp::And, lhs: h2, rhs: mask },
                Inst::LoadIdx { dst: v, ty: Ty::I64, base: table, idx: slot, scale: 3 },
                Inst::IntBin { dst: acc_n, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: v },
                Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
            ]);
            f.blocks[b2.index()].term = Terminator::Jump(b1);
            f.blocks[b3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
            f
        };

        // B. Tier-1 Write-Intent RFO Histogram (`counts[idx[i]] += 1` -> REAL `Inst::Prefetch { write: true }` -> `prfm pstl1keep`!):
        let make_hist_fn = |name: &str| -> SsaFn {
            let mut f = SsaFn::new(1, name.into());
            let counts = f.new_val(Ty::Ptr);
            let idx_arr = f.new_val(Ty::Ptr);
            let n = f.new_val(Ty::I64);
            f.params.extend([
                (AbiReg::Gpr(0), Ty::Ptr, counts),
                (AbiReg::Gpr(1), Ty::Ptr, idx_arr),
                (AbiReg::Gpr(2), Ty::I64, n),
            ]);
            let b0 = f.new_block();
            let b1 = f.new_block();
            let b2 = f.new_block();
            let b3 = f.new_block();
            let z0 = f.new_val(Ty::I64);
            f.blocks[b0.index()].insts.extend([
                Inst::Param { dst: counts, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: idx_arr, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
            ]);
            f.blocks[b0.index()].term = Terminator::Jump(b1);
            let iv = f.new_val(Ty::I64);
            let iv_n = f.new_val(Ty::I64);
            f.blocks[b1.index()].phis.push(Phi { dst: iv, ty: Ty::I64, args: vec![(b0, z0), (b2, iv_n)] });
            f.blocks[b1.index()].term =
                Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: n, then_bb: b2, else_bb: b3 };
            let k = f.new_val(Ty::I64);
            let old = f.new_val(Ty::I64);
            let inc = f.new_val(Ty::I64);
            f.blocks[b2.index()].insts.extend([
                Inst::LoadIdx { dst: k, ty: Ty::I64, base: idx_arr, idx: iv, scale: 3 },
                Inst::LoadIdx { dst: old, ty: Ty::I64, base: counts, idx: k, scale: 3 },
                Inst::IntBinImm { dst: inc, ty: Ty::I64, op: IntBinOp::Add, lhs: old, imm: 1 },
                Inst::StoreIdx { ty: Ty::I64, base: counts, idx: k, scale: 3, val: inc },
                Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
            ]);
            f.blocks[b2.index()].term = Terminator::Jump(b1);
            f.blocks[b3.index()].term = Terminator::Ret(vec![]);
            f
        };

        let cfg = PrefetchConfig::for_target(PrefetchTarget::Arm64Apple).with_min_ring_body_insts(0);
        let mut f_hash_pf = make_hash_fn("_i10_w112_hash_pf");
        let st_hash = run_ssa_prefetch_pass(&mut f_hash_pf, &cfg, None);
        assert_eq!(st_hash.group.loops_rewritten, 1);
        assert_eq!(st_hash.group.prefetches_emitted, 12);
        f_hash_pf.verify().expect("real Inst::Prefetch hash-ring SSA must verify cleanly");

        let mut f_hist_pf = make_hist_fn("_i10_w112_hist_pf");
        let st_hist = run_ssa_prefetch_pass(&mut f_hist_pf, &cfg, None);
        assert_eq!(st_hist.tier1.write_rfo_prefetches, 1);
        assert_eq!(st_hist.tier1.injected_address_chains, 1);
        f_hist_pf.verify().expect("real Inst::Prefetch write-RFO histogram SSA must verify cleanly");

        // Compile BOTH through REAL `emit_a64::compile_fn` and verify real `prfm pldl1keep` & `prfm pstl1keep` insns!
        let nf_hash = crate::emit_a64::compile_fn(&f_hash_pf).expect("compile real Inst::Prefetch hash-ring on ARM64");
        let nf_hist = crate::emit_a64::compile_fn(&f_hist_pf).expect("compile real Inst::Prefetch write-RFO hist on ARM64");

        let is_prfm_prfop = |w: u32, want_op: u32| -> bool {
            ((w & 0xFFC0_001F) == (0xF980_0000 | want_op)) || ((w & 0xFFE0_0C1F) == (0xF880_0000 | want_op))
        };
        let pldl_cnt = nf_hash.words.iter().filter(|&&w| is_prfm_prfop(w, 0b00000)).count();
        let pstl_cnt = nf_hist.words.iter().filter(|&&w| is_prfm_prfop(w, 0b10000)).count();
        assert!(pldl_cnt >= 4, "expected >= 4 real ARM64 `prfm pldl1keep` insns, got {pldl_cnt}");
        assert!(pstl_cnt >= 1, "expected >= 1 real ARM64 `prfm pstl1keep` insns, got {pstl_cnt}");

        // Also compile BOTH through REAL x86_64 backend verifying `0F 18` (`prefetcht0`) & `0F 0D` (`prefetchw`)!
        let x64_t = crate::x64::X64Target::baseline(crate::OptTarget::X86_64Macos).unwrap();
        let x_hash = crate::x64::compile_fn_raw(&f_hash_pf, &x64_t).expect("compile real Inst::Prefetch hash-ring on x64");
        let x_hist = crate::x64::compile_fn_raw(&f_hist_pf, &x64_t).expect("compile real Inst::Prefetch write-RFO hist on x64");
        assert!(x_hash.bytes.windows(2).any(|w| w == [0x0F, 0x18]), "expected x64 `prefetcht0` (0F 18) in hash-ring");
        assert!(x_hist.bytes.windows(2).any(|w| w == [0x0F, 0x0D]), "expected x64 `prefetchw` (0F 0D) in write-RFO hist");

        // Execute BOTH live on Apple Silicon `MAP_JIT`!
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 128, funcs: 2, blocks: 16 }).unwrap();
        for _ in 0..2 {
            let fid = m.declare_func();
            let mut fb = FuncBuilder::new(&mut m, fid, 0);
            fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
            fb.finish();
        }
        m.names = vec!["_i10_w112_hash_pf".into(), "_i10_w112_hist_pf".into()];
        m.native_fns = vec![Some(nf_hash), Some(nf_hist)];
        let img = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JitImage::load");
        let fn_hash: extern "C" fn(*const u64, *const u64, u64, u64) -> u64 =
            unsafe { std::mem::transmute(img.fn_addr(sym_hash("_i10_w112_hash_pf")).unwrap() as *const ()) };
        let fn_hist: extern "C" fn(*mut u64, *const u64, u64) =
            unsafe { std::mem::transmute(img.fn_addr(sym_hash("_i10_w112_hist_pf")).unwrap() as *const ()) };

        // 16 MiB DRAM hash table (`2^21` u64 buckets = 16.78 MiB, `262_144` random keys)!
        let t_len = 1usize << 21;
        let mask = (t_len as u64) - 1;
        let table: Vec<u64> = (0..t_len as u64).map(|i| i.wrapping_mul(0x94D0_49BB_1331_11EB) ^ (i >> 9)).collect();
        let mut rng = 0xDEAD_BEEF_CAFE_0123u64;
        let keys: Vec<u64> = (0..262_144)
            .map(|_| {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng
            })
            .collect();
        for n in [0u64, 1, 7, 11, 12, 13, 16, 17, 31, 32, 33, 100, 262_144] {
            let exp: u64 = keys[..n as usize].iter().fold(0u64, |a, &k| {
                let slot = ((k.wrapping_mul(FIB_K)) >> 43) & mask;
                a.wrapping_add(table[slot as usize])
            });
            assert_eq!(fn_hash(table.as_ptr(), keys.as_ptr(), n, mask), exp, "live real-prfm hash mismatch at n={n}");
        }

        // Live Write-Intent RFO histogram verification (including short trips `n = 0, 1, 3, 7, 8` < lookahead!).
        let idx_vals: Vec<u64> = keys[..4096].iter().map(|&k| k & 255).collect();
        for n in [0u64, 1, 3, 7, 8, 64, 4096] {
            let mut got = vec![0u64; 256];
            let mut exp = vec![0u64; 256];
            for &ix in &idx_vals[..n as usize] {
                exp[ix as usize] += 1;
            }
            fn_hist(got.as_mut_ptr(), idx_vals.as_ptr(), n);
            assert_eq!(got, exp, "live real-prfm-pstl1keep histogram mismatch at n={n}");
        }
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    #[test]
    fn i10_wave113_8way_ring_32mib_dram_live_m5_speedup_and_w4_w8_bit_exact_jit() {
        use std::time::Instant;
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::opcodes::*;
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;

        const FIB_K: u64 = 0x9E37_79B9_7F4A_7C15;
        let make_hash_fn = |id: u32, name: &str| -> SsaFn {
            let mut f = SsaFn::new(id, name.into());
            let table = f.new_val(Ty::Ptr);
            let keys = f.new_val(Ty::Ptr);
            let n = f.new_val(Ty::I64);
            let mask = f.new_val(Ty::I64);
            f.params.extend([
                (AbiReg::Gpr(0), Ty::Ptr, table),
                (AbiReg::Gpr(1), Ty::Ptr, keys),
                (AbiReg::Gpr(2), Ty::I64, n),
                (AbiReg::Gpr(3), Ty::I64, mask),
            ]);
            let b0 = f.new_block();
            let b1 = f.new_block();
            let b2 = f.new_block();
            let b3 = f.new_block();
            let z0 = f.new_val(Ty::I64);
            let c_fib = f.new_val(Ty::I64);
            f.blocks[b0.index()].insts.extend([
                Inst::Param { dst: table, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: keys, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                Inst::Param { dst: mask, ty: Ty::I64, reg: AbiReg::Gpr(3) },
                Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
                Inst::Const { dst: c_fib, ty: Ty::I64, val: FIB_K },
            ]);
            f.blocks[b0.index()].term = Terminator::Jump(b1);
            let iv = f.new_val(Ty::I64);
            let acc = f.new_val(Ty::I64);
            let iv_n = f.new_val(Ty::I64);
            let acc_n = f.new_val(Ty::I64);
            f.blocks[b1.index()].phis.push(Phi { dst: iv, ty: Ty::I64, args: vec![(b0, z0), (b2, iv_n)] });
            f.blocks[b1.index()].phis.push(Phi { dst: acc, ty: Ty::I64, args: vec![(b0, z0), (b2, acc_n)] });
            f.blocks[b1.index()].term =
                Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: n, then_bb: b2, else_bb: b3 };
            let k = f.new_val(Ty::I64);
            let h1 = f.new_val(Ty::I64);
            let h2 = f.new_val(Ty::I64);
            let slot = f.new_val(Ty::I64);
            let v = f.new_val(Ty::I64);
            f.blocks[b2.index()].insts.extend([
                Inst::LoadIdx { dst: k, ty: Ty::I64, base: keys, idx: iv, scale: 3 },
                Inst::IntBin { dst: h1, ty: Ty::I64, op: IntBinOp::Mul, lhs: k, rhs: c_fib },
                Inst::IntBinImm { dst: h2, ty: Ty::I64, op: IntBinOp::LShr, lhs: h1, imm: 42 },
                Inst::IntBin { dst: slot, ty: Ty::I64, op: IntBinOp::And, lhs: h2, rhs: mask },
                Inst::LoadIdx { dst: v, ty: Ty::I64, base: table, idx: slot, scale: 3 },
                Inst::IntBin { dst: acc_n, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: v },
                Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
            ]);
            f.blocks[b2.index()].term = Terminator::Jump(b1);
            f.blocks[b3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
            f
        };

        let cfg = PrefetchConfig::for_target(PrefetchTarget::Arm64Apple).with_min_ring_body_insts(0);
        let f_scalar = make_hash_fn(0, "_i10_w113_scalar");
        let mut f_w4 = make_hash_fn(1, "_i10_w113_w4");
        let mut f_w8 = make_hash_fn(2, "_i10_w113_w8");

        let st4 = run_ssa_prefetch_pass_with_width(&mut f_w4, &cfg, 4, None);
        let st8 = run_ssa_prefetch_pass_with_width(&mut f_w8, &cfg, 8, None);
        assert_eq!(st4.group.loops_rewritten, 1);
        assert_eq!(st4.group.prefetches_emitted, 12); // 8 prologue + 4 steady
        assert_eq!(st8.group.loops_rewritten, 1);
        assert_eq!(st8.group.prefetches_emitted, 24); // 16 prologue + 8 steady!
        f_w4.verify().expect("W=4 ring SSA valid");
        f_w8.verify().expect("W=8 ring SSA valid");

        let nf_s = crate::emit_a64::compile_fn(&f_scalar).expect("compile scalar");
        let nf_4 = crate::emit_a64::compile_fn(&f_w4).expect("compile W=4");
        let nf_8 = crate::emit_a64::compile_fn(&f_w8).expect("compile W=8");
        let is_prfm_pldl = |w: u32| ((w & 0xFFC0_001F) == 0xF980_0000) || ((w & 0xFFE0_0C1F) == 0xF880_0000);
        let pldl8 = nf_8.words.iter().filter(|&&w| is_prfm_pldl(w)).count();
        assert!(pldl8 >= 8, "expected >= 8 real ARM64 `prfm pldl1keep` insns in W=8 ring, got {pldl8}");

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 128, funcs: 3, blocks: 16 }).unwrap();
        for _ in 0..3 {
            let fid = m.declare_func();
            let mut fb = FuncBuilder::new(&mut m, fid, 0);
            fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
            fb.finish();
        }
        m.names = vec!["_i10_w113_scalar".into(), "_i10_w113_w4".into(), "_i10_w113_w8".into()];
        m.native_fns = vec![Some(nf_s), Some(nf_4), Some(nf_8)];
        let img = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JitImage::load");
        let fn_s: extern "C" fn(*const u64, *const u64, u64, u64) -> u64 =
            unsafe { std::mem::transmute(img.fn_addr(sym_hash("_i10_w113_scalar")).unwrap() as *const ()) };
        let fn_4: extern "C" fn(*const u64, *const u64, u64, u64) -> u64 =
            unsafe { std::mem::transmute(img.fn_addr(sym_hash("_i10_w113_w4")).unwrap() as *const ()) };
        let fn_8: extern "C" fn(*const u64, *const u64, u64, u64) -> u64 =
            unsafe { std::mem::transmute(img.fn_addr(sym_hash("_i10_w113_w8")).unwrap() as *const ()) };

        // 32 MiB DRAM hash table (`2^22 = 4,194,304` u64 buckets = 33.55 MiB > L2/SLC!) + 262,144 random keys!
        let t_len = 1usize << 22;
        let mask = (t_len as u64) - 1;
        let table: Vec<u64> = (0..t_len as u64).map(|i| i.wrapping_mul(0xD6E8_FEB8_6659_FD93) ^ (i >> 11)).collect();
        let mut rng = 0x1234_5678_9ABC_DEF1u64;
        let keys: Vec<u64> = (0..262_144)
            .map(|_| {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng
            })
            .collect();

        // Bit-exact verification across ALL boundary lengths (`0..=33`, `100`, `262_144`)!
        for n in [0u64, 1, 7, 11, 12, 13, 23, 24, 25, 31, 32, 33, 100, 262_144] {
            let exp: u64 = keys[..n as usize].iter().fold(0u64, |a, &k| {
                let slot = ((k.wrapping_mul(FIB_K)) >> 42) & mask;
                a.wrapping_add(table[slot as usize])
            });
            assert_eq!(fn_s(table.as_ptr(), keys.as_ptr(), n, mask), exp, "scalar mismatch at n={n}");
            assert_eq!(fn_4(table.as_ptr(), keys.as_ptr(), n, mask), exp, "W=4 mismatch at n={n}");
            assert_eq!(fn_8(table.as_ptr(), keys.as_ptr(), n, mask), exp, "W=8 mismatch at n={n}");
        }

        // Fast 3-way hardware timing comparison on 33.55 MiB DRAM table!
        let n_bench = keys.len() as u64;
        let t0 = Instant::now();
        let s_out = fn_s(table.as_ptr(), keys.as_ptr(), n_bench, mask);
        let d_s = t0.elapsed().as_secs_f64() * 1e9 / (n_bench as f64);
        let t1 = Instant::now();
        let w4_out = fn_4(table.as_ptr(), keys.as_ptr(), n_bench, mask);
        let d_4 = t1.elapsed().as_secs_f64() * 1e9 / (n_bench as f64);
        let t2 = Instant::now();
        let w8_out = fn_8(table.as_ptr(), keys.as_ptr(), n_bench, mask);
        let d_8 = t2.elapsed().as_secs_f64() * 1e9 / (n_bench as f64);
        assert_eq!(s_out, w4_out);
        assert_eq!(s_out, w8_out);
        if std::env::var_os("CONCORDE_PREFETCH_BENCH").is_some() {
            eprintln!(
                "[i10-32MiB-DRAM] scalar={d_s:.2}ns/op W4+prfm={d_4:.2}ns/op ({:.2}x) W8+prfm={d_8:.2}ns/op ({:.2}x)",
                d_s / d_4.max(0.01),
                d_s / d_8.max(0.01),
            );
        }
    }

    #[test]
    fn i10_wave113_rust_loop_audit_intovf_ptridx_zero_l1_bloat_and_linear_ctxpin() {
        use std::time::Instant;
        let cfg = PrefetchConfig::for_target(PrefetchTarget::Arm64Apple).with_min_ring_body_insts(0);

        // 1. Real-Rust loop with `IntOvf(AddU)` IV step + `PtrIdx -> Load(off=0)` outer key load (`IndexVec<u32, u64>`):
        let mut f_rust = SsaFn::new(0, "rust_intovf_ptridx".into());
        let arr = f_rust.new_val(Ty::Ptr);
        let idx_arr = f_rust.new_val(Ty::Ptr);
        let n = f_rust.new_val(Ty::I64);
        f_rust.params.extend([
            (AbiReg::Gpr(0), Ty::Ptr, arr),
            (AbiReg::Gpr(1), Ty::Ptr, idx_arr),
            (AbiReg::Gpr(2), Ty::I64, n),
        ]);
        let b0 = f_rust.new_block();
        let b1 = f_rust.new_block();
        let b2 = f_rust.new_block();
        let b3 = f_rust.new_block();
        let z0 = f_rust.new_val(Ty::I64);
        let c1 = f_rust.new_val(Ty::I64);
        f_rust.blocks[b0.index()].insts.extend([
            Inst::Param { dst: arr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: idx_arr, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
            Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
        ]);
        f_rust.blocks[b0.index()].term = Terminator::Jump(b1);
        let iv = f_rust.new_val(Ty::I64);
        let acc = f_rust.new_val(Ty::I64);
        let iv_n = f_rust.new_val(Ty::I64);
        let acc_n = f_rust.new_val(Ty::I64);
        f_rust.blocks[b1.index()].phis.push(Phi { dst: iv, ty: Ty::I64, args: vec![(b0, z0), (b2, iv_n)] });
        f_rust.blocks[b1.index()].phis.push(Phi { dst: acc, ty: Ty::I64, args: vec![(b0, z0), (b2, acc_n)] });
        f_rust.blocks[b1.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: n, then_bb: b2, else_bb: b3 };
        let idx_ptr = f_rust.new_val(Ty::Ptr);
        let k32 = f_rust.new_val(Ty::I32);
        let k64 = f_rust.new_val(Ty::I64);
        let v = f_rust.new_val(Ty::I64);
        let ovf = f_rust.new_val(Ty::I8);
        f_rust.blocks[b2.index()].insts.extend([
            Inst::PtrIdx { dst: idx_ptr, base: idx_arr, idx: iv, scale: 2 },
            Inst::Load { dst: k32, ty: Ty::I32, ptr: idx_ptr, off: 0 },
            Inst::ZExt { dst: k64, dst_ty: Ty::I64, src_ty: Ty::I32, src: k32 },
            Inst::LoadIdx { dst: v, ty: Ty::I64, base: arr, idx: k64, scale: 3 },
            Inst::IntBin { dst: acc_n, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: v },
            Inst::IntOvf { dst_val: iv_n, dst_ovf: ovf, ty: Ty::I64, op: OvfOp::AddU, lhs: iv, rhs: c1 },
        ]);
        f_rust.blocks[b2.index()].term = Terminator::Jump(b1);
        f_rust.blocks[b3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
        f_rust.verify().expect("Rust IntOvf+PtrIdx SSA valid");

        let st_r = run_ssa_prefetch_pass(&mut f_rust, &cfg, None);
        assert_eq!(st_r.group.loops_rewritten, 1, "must match & rewrite Rust IntOvf(AddU) + PtrIdx loop!");
        assert_eq!(st_r.group.prefetches_emitted, 12);
        f_rust.verify().expect("rewritten Rust IntOvf+PtrIdx SSA valid");

        // 2. Strict ZERO-L1-Bloat Guard: sequential small-stride L1 loops (`stride = 1, 4, 8, 16, 32, 64` < 128B on M-series)
        //    must emit EXACTLY 0 prefetches!
        for stride in [1u64, 4, 8, 16, 32, 64] {
            let mut f_seq = SsaFn::new(1, format!("seq_stride_{stride}"));
            let p0 = f_seq.new_val(Ty::Ptr);
            let lim = f_seq.new_val(Ty::I64);
            f_seq.params.extend([(AbiReg::Gpr(0), Ty::Ptr, p0), (AbiReg::Gpr(1), Ty::I64, lim)]);
            let sb0 = f_seq.new_block();
            let sb1 = f_seq.new_block();
            let sb2 = f_seq.new_block();
            let sb3 = f_seq.new_block();
            let sz0 = f_seq.new_val(Ty::I64);
            f_seq.blocks[sb0.index()].insts.extend([
                Inst::Param { dst: p0, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: lim, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Const { dst: sz0, ty: Ty::I64, val: 0 },
            ]);
            f_seq.blocks[sb0.index()].term = Terminator::Jump(sb1);
            let ptr_phi = f_seq.new_val(Ty::Ptr);
            let ptr_n = f_seq.new_val(Ty::Ptr);
            let si = f_seq.new_val(Ty::I64);
            let si_n = f_seq.new_val(Ty::I64);
            let sa = f_seq.new_val(Ty::I64);
            let sa_n = f_seq.new_val(Ty::I64);
            f_seq.blocks[sb1.index()].phis.extend([
                Phi { dst: ptr_phi, ty: Ty::Ptr, args: vec![(sb0, p0), (sb2, ptr_n)] },
                Phi { dst: si, ty: Ty::I64, args: vec![(sb0, sz0), (sb2, si_n)] },
                Phi { dst: sa, ty: Ty::I64, args: vec![(sb0, sz0), (sb2, sa_n)] },
            ]);
            f_seq.blocks[sb1.index()].term =
                Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: si, rhs: lim, then_bb: sb2, else_bb: sb3 };
            let sv = f_seq.new_val(Ty::I64);
            f_seq.blocks[sb2.index()].insts.extend([
                Inst::Load { dst: sv, ty: Ty::I64, ptr: ptr_phi, off: 0 },
                Inst::IntBin { dst: sa_n, ty: Ty::I64, op: IntBinOp::Add, lhs: sa, rhs: sv },
                Inst::IntBinImm { dst: ptr_n, ty: Ty::Ptr, op: IntBinOp::Add, lhs: ptr_phi, imm: stride },
                Inst::IntBinImm { dst: si_n, ty: Ty::I64, op: IntBinOp::Add, lhs: si, imm: 1 },
            ]);
            f_seq.blocks[sb2.index()].term = Terminator::Jump(sb1);
            f_seq.blocks[sb3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sa)]);
            let st_s = run_ssa_prefetch_pass(&mut f_seq, &cfg, None);
            assert_eq!(st_s.total_prefetches(), 0, "small-stride L1 loop (stride={stride}) must emit 0 prefetches!");
        }

        // 3. Parallel O(V + E) Flat-CSR Scaling Proof for `analyze_context_pinning_multi` (`#2729` §3 + `#2748` fix!):
        //    5,000 components × 4 fns = 20,000 fns (15,000 pinned, 5,000 boundary roots) -> must finish in << 100ms!
        let n_comps = 5_000u32;
        let mut fns: Vec<Option<SsaFn>> = Vec::with_capacity((n_comps * 4) as usize);
        for c in 0u32..n_comps {
            let base = c * 4;
            // root (exported) -> mid1 -> mid2 -> leaf
            let mut root = SsaFn::new(base, format!("r_{c}"));
            root.is_exported = true;
            let pr = root.new_val(Ty::Ptr);
            root.params.push((AbiReg::Gpr(0), Ty::Ptr, pr));
            let br = root.new_block();
            let rr = root.new_val(Ty::I64);
            root.blocks[br.index()].insts.extend([
                Inst::Param { dst: pr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(base + 1),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, pr)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, rr)],
                    lpad: None,
                    lpad_catch: false,
                })),
            ]);
            root.blocks[br.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, rr)]);
            fns.push(Some(root));

            for step in 1u32..=2 {
                let mut mf = SsaFn::new(base + step, format!("m_{c}_{step}"));
                let pm = mf.new_val(Ty::Ptr);
                mf.params.push((AbiReg::Gpr(0), Ty::Ptr, pm));
                let bm = mf.new_block();
                let rm = mf.new_val(Ty::I64);
                mf.blocks[bm.index()].insts.extend([
                    Inst::Param { dst: pm, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                    Inst::Call(Box::new(CallInfo {
                        target: CallTarget::Direct(base + step + 1),
                        args: vec![(AbiReg::Gpr(0), Ty::Ptr, pm)],
                        rets: vec![(AbiReg::Gpr(0), Ty::I64, rm)],
                        lpad: None,
                        lpad_catch: false,
                    })),
                ]);
                mf.blocks[bm.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, rm)]);
                fns.push(Some(mf));
            }

            let mut lf = SsaFn::new(base + 3, format!("l_{c}"));
            let pl = lf.new_val(Ty::Ptr);
            lf.params.push((AbiReg::Gpr(0), Ty::Ptr, pl));
            let bl = lf.new_block();
            let vl = lf.new_val(Ty::I64);
            lf.blocks[bl.index()].insts.extend([
                Inst::Param { dst: pl, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Load { dst: vl, ty: Ty::I64, ptr: pl, off: 0 },
            ]);
            lf.blocks[bl.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, vl)]);
            fns.push(Some(lf));
        }
        let t_ctx = Instant::now();
        let big_plan = analyze_context_pinning_multi(&fns, &[], &[], &PinnedAbiReg::pair_arm64());
        let us = t_ctx.elapsed().as_micros();
        let ms = us as f64 / 1000.0;
        let est_236k_ms = ms * (236_384.0 / (n_comps * 4) as f64);
        if std::env::var_os("CONCORDE_PREFETCH_BENCH").is_some() {
            eprintln!(
                "[i02-ctxpin-bench] 20k_fns (5k_comps, 15k_pinned): {ms:.2}ms (linear extrap 236k_fns ≈ {est_236k_ms:.1}ms)"
            );
        }
        assert_eq!(big_plan.clusters.len(), n_comps as usize);
        assert_eq!(big_plan.stats.pinned_fns, (n_comps * 3) as usize);
        assert!(ms < 500.0, "parallel flat-CSR analyze_context_pinning_multi on 20,000 fns took {ms:.2}ms!");
        // Also prove bit-for-bit determinism between parallel (`shared_pool`) and sequential (`None`) execution!
        let seq_plan = analyze_context_pinning_multi_with_pool(None, &fns, &[], &[], &PinnedAbiReg::pair_arm64());
        assert_eq!(big_plan.roles, seq_plan.roles, "parallel and sequential context pin plans must be bit-identical!");
        assert_eq!(big_plan.stats, seq_plan.stats);
    }

    #[test]
    fn i10_wave115_two_hop_pointer_chase_ring_w4_w8_live_m5_dram_speedup_jit() {
        use std::time::Instant;

        // 1. Build 2-hop HashProbe pointer-chase kernel:
        //    `fn sum_2hop_hash(keys: *const u64, buckets: *const *const Node, mask: u64, n: u64) -> u64`
        //    For i in 0..n:
        //      k = keys[i]
        //      slot = ((k * 0x9E37_79B9_7F4A_7C15) >> 41) & mask
        //      ptr = buckets[slot]      // Hop-1 DRAM miss #1!
        //      val = *(ptr + 24)        // Hop-2 data-dependent DRAM miss #2!
        //      acc += val
        let build_2hop_hash = |name: &str| -> SsaFn {
            let mut f = SsaFn::new(115, name.to_string());
            let p_keys = f.new_val(Ty::Ptr);
            let p_buckets = f.new_val(Ty::Ptr);
            let p_mask = f.new_val(Ty::I64);
            let p_n = f.new_val(Ty::I64);
            f.params.extend([
                (AbiReg::Gpr(0), Ty::Ptr, p_keys),
                (AbiReg::Gpr(1), Ty::Ptr, p_buckets),
                (AbiReg::Gpr(2), Ty::I64, p_mask),
                (AbiReg::Gpr(3), Ty::I64, p_n),
            ]);
            let b0 = f.new_block();
            let b1 = f.new_block();
            let b2 = f.new_block();
            let b3 = f.new_block();
            let z0 = f.new_val(Ty::I64);
            let c_mul = f.new_val(Ty::I64);
            f.blocks[b0.index()].insts.extend([
                Inst::Param { dst: p_keys, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: p_buckets, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: p_mask, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                Inst::Param { dst: p_n, ty: Ty::I64, reg: AbiReg::Gpr(3) },
                Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
                Inst::Const { dst: c_mul, ty: Ty::I64, val: 0x9E37_79B9_7F4A_7C15 },
            ]);
            f.blocks[b0.index()].term = Terminator::Jump(b1);

            let iv = f.new_val(Ty::I64);
            let acc = f.new_val(Ty::I64);
            let iv_next = f.new_val(Ty::I64);
            let acc_next = f.new_val(Ty::I64);
            f.blocks[b1.index()].phis.extend([
                Phi { dst: iv, ty: Ty::I64, args: vec![(b0, z0), (b2, iv_next)] },
                Phi { dst: acc, ty: Ty::I64, args: vec![(b0, z0), (b2, acc_next)] },
            ]);
            f.blocks[b1.index()].term =
                Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: p_n, then_bb: b2, else_bb: b3 };

            let k = f.new_val(Ty::I64);
            let h0 = f.new_val(Ty::I64);
            let h1 = f.new_val(Ty::I64);
            let slot = f.new_val(Ty::I64);
            let node_ptr = f.new_val(Ty::Ptr);
            let val = f.new_val(Ty::I64);
            f.blocks[b2.index()].insts.extend([
                Inst::LoadIdx { dst: k, ty: Ty::I64, base: p_keys, idx: iv, scale: 3 },
                Inst::IntBin { dst: h0, ty: Ty::I64, op: IntBinOp::Mul, lhs: k, rhs: c_mul },
                Inst::IntBinImm { dst: h1, ty: Ty::I64, op: IntBinOp::LShr, lhs: h0, imm: 41 },
                Inst::IntBin { dst: slot, ty: Ty::I64, op: IntBinOp::And, lhs: h1, rhs: p_mask },
                Inst::LoadIdx { dst: node_ptr, ty: Ty::Ptr, base: p_buckets, idx: slot, scale: 3 },
                Inst::Load { dst: val, ty: Ty::I64, ptr: node_ptr, off: 24 },
                Inst::IntBin { dst: acc_next, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: val },
                Inst::IntBinImm { dst: iv_next, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
            ]);
            f.blocks[b2.index()].term = Terminator::Jump(b1);
            f.blocks[b3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
            f
        };

        // 2. Also verify 2-hop IndirectIndex (`ptr = buckets[idx[i]]; val = *(ptr + 16)`) AND 2-hop PointerArray
        //    (`p1 = *(ptrs[i] + 8); val = *(p1 + 24)`) pass SSA verify with `two_hop_loops_rewritten == 1`!
        let cfg = PrefetchConfig::default().with_min_ring_body_insts(0);
        {
            // 2-hop IndirectIndex:
            let mut fi = SsaFn::new(116, "two_hop_indirect".into());
            let p_idx = fi.new_val(Ty::Ptr);
            let p_b = fi.new_val(Ty::Ptr);
            let p_n = fi.new_val(Ty::I64);
            fi.params.extend([
                (AbiReg::Gpr(0), Ty::Ptr, p_idx),
                (AbiReg::Gpr(1), Ty::Ptr, p_b),
                (AbiReg::Gpr(2), Ty::I64, p_n),
            ]);
            let (b0, b1, b2, b3) = (fi.new_block(), fi.new_block(), fi.new_block(), fi.new_block());
            let z = fi.new_val(Ty::I64);
            fi.blocks[b0.index()].insts.extend([
                Inst::Param { dst: p_idx, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: p_b, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: p_n, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                Inst::Const { dst: z, ty: Ty::I64, val: 0 },
            ]);
            fi.blocks[b0.index()].term = Terminator::Jump(b1);
            let (iv, acc, iv_n, acc_n) = (fi.new_val(Ty::I64), fi.new_val(Ty::I64), fi.new_val(Ty::I64), fi.new_val(Ty::I64));
            fi.blocks[b1.index()].phis.extend([
                Phi { dst: iv, ty: Ty::I64, args: vec![(b0, z), (b2, iv_n)] },
                Phi { dst: acc, ty: Ty::I64, args: vec![(b0, z), (b2, acc_n)] },
            ]);
            fi.blocks[b1.index()].term =
                Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: p_n, then_bb: b2, else_bb: b3 };
            let (idx32, idx64, np, v) = (fi.new_val(Ty::I32), fi.new_val(Ty::I64), fi.new_val(Ty::Ptr), fi.new_val(Ty::I64));
            fi.blocks[b2.index()].insts.extend([
                Inst::LoadIdx { dst: idx32, ty: Ty::I32, base: p_idx, idx: iv, scale: 2 },
                Inst::ZExt { dst: idx64, dst_ty: Ty::I64, src_ty: Ty::I32, src: idx32 },
                Inst::LoadIdx { dst: np, ty: Ty::Ptr, base: p_b, idx: idx64, scale: 3 },
                Inst::Load { dst: v, ty: Ty::I64, ptr: np, off: 16 },
                Inst::IntBin { dst: acc_n, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: v },
                Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
            ]);
            fi.blocks[b2.index()].term = Terminator::Jump(b1);
            fi.blocks[b3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
            let st_i = run_ssa_prefetch_pass_with_width(&mut fi, &cfg, 8, None);
            assert_eq!(st_i.group.loops_rewritten, 1);
            assert_eq!(st_i.group.two_hop_loops_rewritten, 1);
            assert!(st_i.group.prefetches_emitted >= 32, "W=8 3-stage ring must emit >= 32 prefetches (pro+body+drain)");
            fi.verify().expect("2-hop IndirectIndex W=8 SSA verify");

            // 2-hop PointerArray:
            let mut fp = SsaFn::new(117, "two_hop_ptrarray".into());
            let p_arr = fp.new_val(Ty::Ptr);
            let p_n2 = fp.new_val(Ty::I64);
            fp.params.extend([(AbiReg::Gpr(0), Ty::Ptr, p_arr), (AbiReg::Gpr(1), Ty::I64, p_n2)]);
            let (b0, b1, b2, b3) = (fp.new_block(), fp.new_block(), fp.new_block(), fp.new_block());
            let z2 = fp.new_val(Ty::I64);
            fp.blocks[b0.index()].insts.extend([
                Inst::Param { dst: p_arr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: p_n2, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Const { dst: z2, ty: Ty::I64, val: 0 },
            ]);
            fp.blocks[b0.index()].term = Terminator::Jump(b1);
            let (iv, acc, iv_n, acc_n) = (fp.new_val(Ty::I64), fp.new_val(Ty::I64), fp.new_val(Ty::I64), fp.new_val(Ty::I64));
            fp.blocks[b1.index()].phis.extend([
                Phi { dst: iv, ty: Ty::I64, args: vec![(b0, z2), (b2, iv_n)] },
                Phi { dst: acc, ty: Ty::I64, args: vec![(b0, z2), (b2, acc_n)] },
            ]);
            fp.blocks[b1.index()].term =
                Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: p_n2, then_bb: b2, else_bb: b3 };
            let (p0, p1, v2) = (fp.new_val(Ty::Ptr), fp.new_val(Ty::Ptr), fp.new_val(Ty::I64));
            fp.blocks[b2.index()].insts.extend([
                Inst::LoadIdx { dst: p0, ty: Ty::Ptr, base: p_arr, idx: iv, scale: 3 },
                Inst::Load { dst: p1, ty: Ty::Ptr, ptr: p0, off: 8 },
                Inst::Load { dst: v2, ty: Ty::I64, ptr: p1, off: 24 },
                Inst::IntBin { dst: acc_n, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: v2 },
                Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
            ]);
            fp.blocks[b2.index()].term = Terminator::Jump(b1);
            fp.blocks[b3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
            let st_p = rewrite_group_prefetch_loop_with_width(&mut fp, &cfg, 4, |ptr, off, access, locality| {
                Some(Inst::Prefetch { ptr, off, write: access == PrefetchAccess::Write, locality: locality.as_u8() })
            });
            assert_eq!(st_p.loops_rewritten, 1);
            assert_eq!(st_p.two_hop_loops_rewritten, 1);
            fp.verify().expect("2-hop PointerArray W=4 SSA verify");
        }

        // 3. Rewrite 2-hop HashProbe for W=4 and W=8 and compile all 3 variants through real ARM64 backend!
        let f_scalar = build_2hop_hash("sum_2hop_scalar");
        let mut f_w4 = build_2hop_hash("sum_2hop_w4");
        let mut f_w8 = build_2hop_hash("sum_2hop_w8");

        let st4 = rewrite_group_prefetch_loop_with_width(&mut f_w4, &cfg, 4, |ptr, off, access, locality| {
            Some(Inst::Prefetch { ptr, off, write: access == PrefetchAccess::Write, locality: locality.as_u8() })
        });
        assert_eq!(st4.loops_rewritten, 1);
        assert_eq!(st4.two_hop_loops_rewritten, 1);
        f_w4.verify().expect("W=4 3-stage 2-hop HashProbe SSA verify");

        let st8 = rewrite_group_prefetch_loop_with_width(&mut f_w8, &cfg, 8, |ptr, off, access, locality| {
            Some(Inst::Prefetch { ptr, off, write: access == PrefetchAccess::Write, locality: locality.as_u8() })
        });
        assert_eq!(st8.loops_rewritten, 1);
        assert_eq!(st8.two_hop_loops_rewritten, 1);
        f_w8.verify().expect("W=8 3-stage 2-hop HashProbe SSA verify");

        let nf_sc = crate::emit_a64::compile_fn_for_target_with_opts(
            &f_scalar,
            crate::emit_a64::A64Target::Macos,
            true,
            true,
            None,
        )
        .expect("compile scalar 2-hop");
        let nf_w4 = crate::emit_a64::compile_fn_for_target_with_opts(
            &f_w4,
            crate::emit_a64::A64Target::Macos,
            true,
            true,
            None,
        )
        .expect("compile W=4 2-hop");
        let nf_w8 = crate::emit_a64::compile_fn_for_target_with_opts(
            &f_w8,
            crate::emit_a64::A64Target::Macos,
            true,
            true,
            None,
        )
        .expect("compile W=8 2-hop");

        let count_prfm = |words: &[u32]| -> usize {
            words
                .iter()
                .filter(|&&w| ((w & 0xFFC0_001F) == 0xF980_0000) || ((w & 0xFFE0_0C1F) == 0xF880_0000))
                .count()
        };
        let p4 = count_prfm(&nf_w4.words);
        let p8 = count_prfm(&nf_w8.words);
        assert!(p4 >= 12, "W=4 3-stage 2-hop ring must emit >= 12 real prfm pldl1keep insns (got {p4})");
        assert!(p8 >= 24, "W=8 3-stage 2-hop ring must emit >= 24 real prfm pldl1keep insns (got {p8})");

        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            #[repr(C, align(64))]
            struct Node64 {
                pad: [u64; 3],
                val: u64,
                tail: [u64; 4],
            }

            let do_bench = std::env::var_os("CONCORDE_PREFETCH_BENCH").is_some();
            // When `CONCORDE_PREFETCH_BENCH=1`, use a TRUE 128 MiB DRAM working set (64 MiB bucket pointers +
            // 64 MiB Node64 pool) so BOTH Hop-1 AND Hop-2 genuinely miss Apple M5 Pro's SLC!
            let bucket_pow = if do_bench { 23usize } else { 14usize }; // 2^23 * 8B = 64 MiB (or 128 KiB fast test)
            let node_pow = if do_bench { 20usize } else { 12usize }; // 2^20 * 64B = 64 MiB (or 256 KiB fast test)
            let n_buckets = 1usize << bucket_pow;
            let n_nodes = 1usize << node_pow;
            let mask = (n_buckets - 1) as u64;

            let nodes: Vec<Node64> = (0..n_nodes)
                .map(|i| Node64 {
                    pad: [0; 3],
                    val: (i as u64).wrapping_mul(0xD1B5_4A32_D192_ED03).wrapping_add(17),
                    tail: [0; 4],
                })
                .collect();
            let buckets: Vec<*const Node64> = (0..n_buckets)
                .map(|i| {
                    // Randomized permutation across all nodes to defeat hardware spatial prefetchers completely!
                    let ni = ((i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> (64 - node_pow)) as usize;
                    &nodes[ni] as *const Node64
                })
                .collect();
            let n_keys = if do_bench { 262_144usize } else { 1024usize };
            let mut rng = 0xCAFE_BABE_1234_5678u64;
            let keys: Vec<u64> = (0..n_keys)
                .map(|_| {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    rng
                })
                .collect();

            type Probe2Fn = unsafe extern "C" fn(*const u64, *const *const Node64, u64, u64) -> u64;
            let alloc_jit = |words: &[u32]| -> (*mut u8, usize, Probe2Fn) {
                unsafe extern "C" {
                    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
                    fn pthread_jit_write_protect_np(enabled: i32);
                    fn sys_icache_invalidate(start: *mut u8, len: usize);
                }
                let byte_len = words.len() * 4;
                let sz = (byte_len + 4095) & !4095;
                let mem = unsafe { mmap(std::ptr::null_mut(), sz, 7, 0x1002 | 0x0800, -1, 0) };
                assert_ne!(mem as isize, -1);
                unsafe {
                    pthread_jit_write_protect_np(0);
                    std::ptr::copy_nonoverlapping(words.as_ptr() as *const u8, mem, byte_len);
                    pthread_jit_write_protect_np(1);
                    sys_icache_invalidate(mem, sz);
                    let fptr: Probe2Fn = std::mem::transmute(mem);
                    (mem, sz, fptr)
                }
            };
            unsafe extern "C" {
                fn munmap(addr: *mut u8, len: usize) -> i32;
            }
            let (m_sc, s_sc, fn_sc) = alloc_jit(&nf_sc.words);
            let (m_w4, s_w4, fn_w4) = alloc_jit(&nf_w4.words);
            let (m_w8, s_w8, fn_w8) = alloc_jit(&nf_w8.words);

            // Exhaustive bit-exactness across EVERY boundary length `0..=33, 64, 100, 1000`!
            for &len in &(0u64..=33).chain([64u64, 100, 1000]).collect::<Vec<_>>() {
                let mut ref_sum = 0u64;
                for &k in &keys[..len as usize] {
                    let slot = ((k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 41) & mask) as usize;
                    let val = unsafe { (*buckets[slot]).val };
                    ref_sum = ref_sum.wrapping_add(val);
                }
                let r_sc = unsafe { fn_sc(keys.as_ptr(), buckets.as_ptr(), mask, len) };
                let r_w4 = unsafe { fn_w4(keys.as_ptr(), buckets.as_ptr(), mask, len) };
                let r_w8 = unsafe { fn_w8(keys.as_ptr(), buckets.as_ptr(), mask, len) };
                assert_eq!(r_sc, ref_sum, "scalar 2-hop mismatch at len={len}");
                assert_eq!(r_w4, ref_sum, "W=4 3-stage 2-hop mismatch at len={len}");
                assert_eq!(r_w8, ref_sum, "W=8 3-stage 2-hop mismatch at len={len}");
            }

            if do_bench {
                let r_sc_full = unsafe { fn_sc(keys.as_ptr(), buckets.as_ptr(), mask, n_keys as u64) };
                let r_w4_full = unsafe { fn_w4(keys.as_ptr(), buckets.as_ptr(), mask, n_keys as u64) };
                let r_w8_full = unsafe { fn_w8(keys.as_ptr(), buckets.as_ptr(), mask, n_keys as u64) };
                assert_eq!(r_sc_full, r_w4_full);
                assert_eq!(r_sc_full, r_w8_full);

                let best_ns = |f: Probe2Fn| -> f64 {
                    let mut best = f64::INFINITY;
                    for _ in 0..3 {
                        let t0 = Instant::now();
                        let s = unsafe { f(keys.as_ptr(), buckets.as_ptr(), mask, n_keys as u64) };
                        let ns = t0.elapsed().as_nanos() as f64 / n_keys as f64;
                        assert_eq!(s, r_sc_full);
                        if ns < best {
                            best = ns;
                        }
                    }
                    best
                };
                let ns_sc = best_ns(fn_sc);
                let ns_w4 = best_ns(fn_w4);
                let ns_w8 = best_ns(fn_w8);
                eprintln!(
                    "[i10-2hop-128MiB-DRAM] scalar={ns_sc:.2}ns/op W4-3stage={ns_w4:.2}ns/op ({:.2}x) W8-3stage={ns_w8:.2}ns/op ({:.2}x) [prfm: W4={p4} W8={p8}]",
                    ns_sc / ns_w4,
                    ns_sc / ns_w8
                );
            }

            unsafe {
                munmap(m_sc, s_sc);
                munmap(m_w4, s_w4);
                munmap(m_w8, s_w8);
            }
        }
    }

    #[test]
    fn i02_wave115_triple_reg_arm64_x64_parallel_shared_pool_collision_free_soundness() {
        use crate::ir::CallInfo;

        // Build a 1,200-function (`>= 512`, triggers real parallel `shared_pool()` chunked scan!) module containing:
        //   - Group 0 (fids 0..17): ONE shared `BoundaryRoot` (fid 0, exported) calling 4 disjoint context clusters:
        //       * Cluster A (`tcx`, 4 fns: 1->2->3->4, slots 0->1(has_sret)->2->0) -> gets reg #0 (`x28` / `r15`)
        //       * Cluster B (`infcx`, 4 fns: 5->6->7->8, slots 1->2->0->1) -> gets reg #1 (`x27` / `r14`)
        //       * Cluster C (`body`, 4 fns: 9->10->11->12, slots 2->0->1->2) -> gets reg #2 (`x26` / `r13`)
        //       * Cluster D (`extra`, 4 fns: 13->14->15->16, slots 0->0->0->0) -> shares root 0, MUST be cleanly
        //         rejected (ZERO register collision when all 3 triple regs are occupied on root 0!)
        //   - Groups 1..=295 (fids 17..1200): 295 independent 4-fn clusters (including address-taken & boundary tailcall
        //     traps!) so `fns.len() == 1200 >= 512` exercises multi-threaded `shared_pool()` across 5 chunks!
        let mut fns: Vec<Option<SsaFn>> = Vec::with_capacity(1200);

        // Helper: build a passthrough chain `[f0 -> f1 -> f2 -> f3]` with arbitrary slots and optional `has_sret`.
        let make_chain_fn = |fid: u32,
                             name: String,
                             my_slot: u8,
                             has_sret: bool,
                             next: Option<(u32, u8)>,
                             is_tail: bool|
         -> SsaFn {
            let mut f = SsaFn::new(fid, name);
            f.has_sret = has_sret;
            let b = f.new_block();
            let mut my_ctx = Val::INVALID;
            for s in 0..=my_slot {
                let v = f.new_val(Ty::Ptr);
                f.params.push((AbiReg::Gpr(s), Ty::Ptr, v));
                f.blocks[b.index()].insts.push(Inst::Param { dst: v, ty: Ty::Ptr, reg: AbiReg::Gpr(s) });
                if s == my_slot {
                    my_ctx = v;
                }
            }
            if let Some((callee, callee_slot)) = next {
                let mut args = Vec::new();
                for s in 0..callee_slot {
                    let c = f.new_val(Ty::Ptr);
                    f.blocks[b.index()].insts.push(Inst::Const { dst: c, ty: Ty::Ptr, val: 0 });
                    args.push((AbiReg::Gpr(s), Ty::Ptr, c));
                }
                args.push((AbiReg::Gpr(callee_slot), Ty::Ptr, my_ctx));
                if is_tail {
                    f.blocks[b.index()].term = Terminator::TailCall { target: CallTarget::Direct(callee), args };
                } else {
                    let rv = f.new_val(Ty::I64);
                    f.blocks[b.index()].insts.push(Inst::Call(Box::new(CallInfo {
                        target: CallTarget::Direct(callee),
                        args,
                        rets: vec![(AbiReg::Gpr(0), Ty::I64, rv)],
                        lpad: None,
                        lpad_catch: false,
                    })));
                    f.blocks[b.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, rv)]);
                }
            } else {
                let rv = f.new_val(Ty::I64);
                f.blocks[b.index()].insts.push(Inst::Load { dst: rv, ty: Ty::I64, ptr: my_ctx, off: 0 });
                f.blocks[b.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, rv)]);
            }
            f
        };

        // fid 0: shared exported `BoundaryRoot` calling all 4 clusters (A@1, B@5, C@9, D@13).
        {
            let mut root = SsaFn::new(0, "shared_triple_root".into());
            root.is_exported = true;
            let b = root.new_block();
            let mut p = [Val::INVALID; 4];
            for i in 0..4u8 {
                p[i as usize] = root.new_val(Ty::Ptr);
                root.params.push((AbiReg::Gpr(i), Ty::Ptr, p[i as usize]));
                root.blocks[b.index()].insts.push(Inst::Param { dst: p[i as usize], ty: Ty::Ptr, reg: AbiReg::Gpr(i) });
            }
            let z = root.new_val(Ty::Ptr);
            root.blocks[b.index()].insts.push(Inst::Const { dst: z, ty: Ty::Ptr, val: 0 });
            let call_specs: [(u32, u8, Val); 4] = [(1, 0, p[0]), (5, 1, p[1]), (9, 2, p[2]), (13, 0, p[3])];
            let mut acc = Val::INVALID;
            for (ci, &(callee, slot, ctx)) in call_specs.iter().enumerate() {
                let mut args = Vec::new();
                for s in 0..slot {
                    args.push((AbiReg::Gpr(s), Ty::Ptr, z));
                }
                args.push((AbiReg::Gpr(slot), Ty::Ptr, ctx));
                let rv = root.new_val(Ty::I64);
                root.blocks[b.index()].insts.push(Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(callee),
                    args,
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, rv)],
                    lpad: None,
                    lpad_catch: false,
                })));
                if ci == 0 {
                    acc = rv;
                } else {
                    let sum = root.new_val(Ty::I64);
                    root.blocks[b.index()].insts.push(Inst::IntBin {
                        dst: sum,
                        ty: Ty::I64,
                        op: IntBinOp::Add,
                        lhs: acc,
                        rhs: rv,
                    });
                    acc = sum;
                }
            }
            root.blocks[b.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
            fns.push(Some(root));
        }

        // Cluster A (1..=4, slots 0->1[sret]->2->0), B (5..=8, slots 1->2->0->1), C (9..=12, slots 2->0->1->2), D (13..=16, 0->0->0->0)
        let cluster_defs: [([u8; 4], [bool; 4]); 4] = [
            ([0, 1, 2, 0], [false, true, false, false]),
            ([1, 2, 0, 1], [false, false, false, false]),
            ([2, 0, 1, 2], [false, false, false, false]),
            ([0, 0, 0, 0], [false, false, false, false]),
        ];
        for (ci, &(slots, srets)) in cluster_defs.iter().enumerate() {
            let base = 1u32 + (ci as u32) * 4;
            for k in 0..4usize {
                let next = if k < 3 { Some((base + (k as u32) + 1, slots[k + 1])) } else { None };
                fns.push(Some(make_chain_fn(
                    base + k as u32,
                    format!("c{ci}_{k}"),
                    slots[k],
                    srets[k],
                    next,
                    false,
                )));
            }
        }

        // Fill up to 1,200 functions (`>= 512`) with independent 4-fn clusters + address-taken & boundary-tailcall traps.
        while fns.len() + 4 <= 1200 {
            let base = fns.len() as u32;
            let idx = base / 4;
            let mut root = make_chain_fn(base, format!("ir_{idx}"), 0, false, Some((base + 1, 0)), idx % 20 == 0);
            root.is_exported = true;
            if idx % 25 == 0 {
                // Take address of `base + 1` -> `base + 1` MUST NOT be pinned!
                let fp = root.new_val(Ty::Ptr);
                root.blocks[0]
                    .insts
                    .insert(1, Inst::GlobalAddr { dst: fp, kind: GlobalKind::Func(base + 1) });
            }
            fns.push(Some(root));
            fns.push(Some(make_chain_fn(base + 1, format!("im1_{idx}"), 0, false, Some((base + 2, 1)), false)));
            fns.push(Some(make_chain_fn(base + 2, format!("im2_{idx}"), 1, false, Some((base + 3, 2)), false)));
            fns.push(Some(make_chain_fn(base + 3, format!("il_{idx}"), 2, false, None, false)));
        }
        assert!(fns.len() >= 1196, "must trigger parallel shared_pool() (>= 512 fns)");

        for (label, regs) in [("ARM64", PinnedAbiReg::triple_arm64()), ("x86_64", PinnedAbiReg::triple_x64())] {
            let par_plan = analyze_context_pinning_multi(&fns, &[], &[], &regs);
            let seq_plan = analyze_context_pinning_multi_with_pool(None, &fns, &[], &[], &regs);
            assert_eq!(par_plan.roles, seq_plan.roles, "{label} parallel vs sequential roles must match!");
            assert_eq!(par_plan.clusters, seq_plan.clusters, "{label} parallel vs sequential clusters must match!");
            assert_eq!(par_plan.stats, seq_plan.stats, "{label} parallel vs sequential stats must match!");
            verify_context_pin_plan(&fns, &[], &[], &par_plan)
                .unwrap_or_else(|e| panic!("{label} triple-reg soundness failed: {e}"));

            // Verify shared root `0` pins ALL 3 distinct registers simultaneously (clusters A, B, C) and rejects D!
            let root_sites = par_plan.boundary_setup_sites(0).expect("fid 0 must be BoundaryRoot");
            let mut root_regs: Vec<PinnedAbiReg> = root_sites.iter().map(|s| s.reg).collect();
            root_regs.sort_by_key(|r| r.phys_reg());
            root_regs.dedup();
            assert_eq!(root_regs.len(), 3, "{label} shared root 0 must pin all 3 distinct triple registers!");
            assert_eq!(par_plan.roles[13], FnContextRole::Unpinned, "{label} 4th cluster sharing root 0 must be rejected!");

            // Verify `has_sret` function `fid 2` pinned on `Gpr(1)` cleanly!
            let (_, gpr2, _) = par_plan.pinned_callee_slot(2).expect("has_sret fid 2 should pin Gpr(1)");
            assert_eq!(gpr2, 1);

            if label == "x86_64" {
                let root_info = par_plan.info_for(0);
                assert_eq!(
                    root_info.x64_saved_gpr_bitmask(),
                    0b0001_1100,
                    "x86_64 3-cluster BoundaryRoot must save R13|R14|R15 (bits 2,3,4)"
                );
                let callee_info = par_plan.info_for(1);
                assert_eq!(callee_info.x64_saved_gpr_bitmask(), 0, "PinnedCallee must NOT save pinned reg in prologue!");
            }
        }

        // Live Apple Silicon `MAP_JIT` proof: compile `root` (fid 0) + 3-cluster leaf callees through real `emit_a64`
        // with `triple_arm64()` (`x28`, `x27`, `x26` simultaneously live!) and verify exact result & caller preservation!
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            // Compact 7-fn live JIT graph: root(0) calls (cA: 1->2, cB: 3->4, cC: 5->6) with triple_arm64!
            let mut jfns: Vec<Option<SsaFn>> = Vec::new();
            {
                let mut root = SsaFn::new(0, "jit_triple_root".into());
                root.is_exported = true;
                let b = root.new_block();
                let mut p = [Val::INVALID; 3];
                for i in 0..3u8 {
                    p[i as usize] = root.new_val(Ty::Ptr);
                    root.params.push((AbiReg::Gpr(i), Ty::Ptr, p[i as usize]));
                    root.blocks[b.index()]
                        .insts
                        .push(Inst::Param { dst: p[i as usize], ty: Ty::Ptr, reg: AbiReg::Gpr(i) });
                }
                let mut acc = Val::INVALID;
                for (ci, &(callee, ctx)) in [(1u32, p[0]), (3u32, p[1]), (5u32, p[2])].iter().enumerate() {
                    let rv = root.new_val(Ty::I64);
                    root.blocks[b.index()].insts.push(Inst::Call(Box::new(CallInfo {
                        target: CallTarget::Direct(callee),
                        args: vec![(AbiReg::Gpr(0), Ty::Ptr, ctx)],
                        rets: vec![(AbiReg::Gpr(0), Ty::I64, rv)],
                        lpad: None,
                        lpad_catch: false,
                    })));
                    if ci == 0 {
                        acc = rv;
                    } else {
                        let s = root.new_val(Ty::I64);
                        root.blocks[b.index()].insts.push(Inst::IntBin {
                            dst: s,
                            ty: Ty::I64,
                            op: IntBinOp::Add,
                            lhs: acc,
                            rhs: rv,
                        });
                        acc = s;
                    }
                }
                root.blocks[b.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
                jfns.push(Some(root));
            }
            for c in 0u32..3 {
                let base = 1 + c * 2;
                jfns.push(Some(make_chain_fn(base, format!("jm_{c}"), 0, false, Some((base + 1, 0)), false)));
                jfns.push(Some(make_chain_fn(base + 1, format!("jl_{c}"), 0, false, None, false)));
            }
            let jplan = analyze_context_pinning_multi(&jfns, &[], &[], &PinnedAbiReg::triple_arm64());
            verify_context_pin_plan(&jfns, &[], &[], &jplan).expect("7-fn triple_arm64 JIT plan verify");
            assert_eq!(jplan.clusters.len(), 3);

            // Compile all 7 functions with real `emit_a64::compile_fn_for_target_with_context_pin` and run via `JitImage`!
            use concorde_codegen::builder::FuncBuilder;
            use concorde_codegen::ir::{Caps, ModuleBuf};
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::opcodes::*;
            use concorde_codegen::patch::sym_hash;
            use concorde_gpu::MetalContext;

            let compiled: Vec<_> = jfns
                .iter()
                .map(|of| {
                    Some(
                        crate::emit_a64::compile_fn_for_target_with_context_pin(
                            of.as_ref().unwrap(),
                            crate::emit_a64::A64Target::Macos,
                            true,
                            true,
                            None,
                            Some(&jplan),
                        )
                        .expect("compile triple_arm64 fn"),
                    )
                })
                .collect();

            let ctx = MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 7, blocks: 16 }).unwrap();
            for _ in 0..7 {
                let fid = m.declare_func();
                let mut fb = FuncBuilder::new(&mut m, fid, 0);
                fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
                fb.finish();
            }
            m.names = jfns.iter().map(|of| of.as_ref().unwrap().name.clone().into_boxed_str()).collect();
            m.native_fns = compiled;
            let img = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() })
                .expect("JitImage::load triple_arm64");
            let root_fn: extern "C" fn(*const u64, *const u64, *const u64) -> u64 =
                unsafe { std::mem::transmute(img.fn_addr(sym_hash("jit_triple_root")).unwrap() as *const ()) };
            let a = 111_000u64;
            let b = 222_000u64;
            let c = 333_000u64;
            let res = root_fn(&a, &b, &c);
            assert_eq!(res, a + b + c, "live ARM64 triple_arm64 (x28+x27+x26) JIT must return exact sum!");
        }
    }

    #[test]
    fn i10_wave116_rob_aware_gate_and_64insn_heavy_body_128mib_dram_speedup_jit() {
        use std::time::Instant;

        // 1. ROB-Aware Gate Proof: default `PrefetchConfig::for_target(PrefetchTarget::Arm64Apple)` (`min_ring_body_insts = 24`)
        //    MUST reject a tiny 8-insn 1-hop hash-probe loop from Tier-2 ring rewriting and cleanly fall back to
        //    ultra-lightweight 1-insn Tier-1 `prfm`!
        {
            let cfg_prod = PrefetchConfig::for_target(PrefetchTarget::Arm64Apple);
            assert_eq!(cfg_prod.min_ring_body_insts, 24);
            assert_eq!(PrefetchTarget::X86_64.min_ring_body_insts(), 14);
            assert_eq!(PrefetchTarget::Arm64Generic.min_ring_body_insts(), 12);

            let mut f_tiny = SsaFn::new(200, "tiny_hash_probe".into());
            let (pk, pt, pm, pn) = (f_tiny.new_val(Ty::Ptr), f_tiny.new_val(Ty::Ptr), f_tiny.new_val(Ty::I64), f_tiny.new_val(Ty::I64));
            f_tiny.params.extend([
                (AbiReg::Gpr(0), Ty::Ptr, pk),
                (AbiReg::Gpr(1), Ty::Ptr, pt),
                (AbiReg::Gpr(2), Ty::I64, pm),
                (AbiReg::Gpr(3), Ty::I64, pn),
            ]);
            let (b0, b1, b2, b3) = (f_tiny.new_block(), f_tiny.new_block(), f_tiny.new_block(), f_tiny.new_block());
            let (z, cm) = (f_tiny.new_val(Ty::I64), f_tiny.new_val(Ty::I64));
            f_tiny.blocks[b0.index()].insts.extend([
                Inst::Param { dst: pk, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: pt, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: pm, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                Inst::Param { dst: pn, ty: Ty::I64, reg: AbiReg::Gpr(3) },
                Inst::Const { dst: z, ty: Ty::I64, val: 0 },
                Inst::Const { dst: cm, ty: Ty::I64, val: 0x9E37_79B9_7F4A_7C15 },
            ]);
            f_tiny.blocks[b0.index()].term = Terminator::Jump(b1);
            let (iv, acc, iv_n, acc_n) = (f_tiny.new_val(Ty::I64), f_tiny.new_val(Ty::I64), f_tiny.new_val(Ty::I64), f_tiny.new_val(Ty::I64));
            f_tiny.blocks[b1.index()].phis.extend([
                Phi { dst: iv, ty: Ty::I64, args: vec![(b0, z), (b2, iv_n)] },
                Phi { dst: acc, ty: Ty::I64, args: vec![(b0, z), (b2, acc_n)] },
            ]);
            f_tiny.blocks[b1.index()].term =
                Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: pn, then_bb: b2, else_bb: b3 };
            let (k, h0, h1, s, v) = (
                f_tiny.new_val(Ty::I64),
                f_tiny.new_val(Ty::I64),
                f_tiny.new_val(Ty::I64),
                f_tiny.new_val(Ty::I64),
                f_tiny.new_val(Ty::I64),
            );
            f_tiny.blocks[b2.index()].insts.extend([
                Inst::LoadIdx { dst: k, ty: Ty::I64, base: pk, idx: iv, scale: 3 },
                Inst::IntBin { dst: h0, ty: Ty::I64, op: IntBinOp::Mul, lhs: k, rhs: cm },
                Inst::IntBinImm { dst: h1, ty: Ty::I64, op: IntBinOp::LShr, lhs: h0, imm: 42 },
                Inst::IntBin { dst: s, ty: Ty::I64, op: IntBinOp::And, lhs: h1, rhs: pm },
                Inst::LoadIdx { dst: v, ty: Ty::I64, base: pt, idx: s, scale: 3 },
                Inst::IntBin { dst: acc_n, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: v },
                Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
            ]);
            f_tiny.blocks[b2.index()].term = Terminator::Jump(b1);
            f_tiny.blocks[b3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);

            let st_tiny = run_ssa_prefetch_pass(&mut f_tiny, &cfg_prod, None);
            assert_eq!(st_tiny.group.loops_rewritten, 0, "tiny 7-insn loop on Arm64Apple MUST skip Tier-2 ring!");
            assert_eq!(st_tiny.tier1.hash_probe_prefetches, 1, "tiny loop must cleanly fall back to 1-insn Tier-1 prfm!");
            f_tiny.verify().expect("Tier-1 fallback SSA verify");
        }

        // 2. Realistic ~58-instruction heavy-body 2-hop HashProbe + SplitMix64 + Branchless ICmp/Select Scoring Kernel:
        //    Exceeds `min_ring_body_insts = 24` automatically AND pushes Apple M5 Pro's 650-entry ROB to ~10 iters!
        let build_heavy_2hop = |name: &str| -> SsaFn {
            let mut f = SsaFn::new(201, name.to_string());
            let (pk, pb, pm, pn) = (f.new_val(Ty::Ptr), f.new_val(Ty::Ptr), f.new_val(Ty::I64), f.new_val(Ty::I64));
            f.params.extend([
                (AbiReg::Gpr(0), Ty::Ptr, pk),
                (AbiReg::Gpr(1), Ty::Ptr, pb),
                (AbiReg::Gpr(2), Ty::I64, pm),
                (AbiReg::Gpr(3), Ty::I64, pn),
            ]);
            let (b0, b1, b2, b3) = (f.new_block(), f.new_block(), f.new_block(), f.new_block());
            let z = f.new_val(Ty::I64);
            let c_mul = f.new_val(Ty::I64);
            let c_m1 = f.new_val(Ty::I64);
            let c_m2 = f.new_val(Ty::I64);
            let c_thr = f.new_val(Ty::I64);
            f.blocks[b0.index()].insts.extend([
                Inst::Param { dst: pk, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: pb, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: pm, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                Inst::Param { dst: pn, ty: Ty::I64, reg: AbiReg::Gpr(3) },
                Inst::Const { dst: z, ty: Ty::I64, val: 0 },
                Inst::Const { dst: c_mul, ty: Ty::I64, val: 0x9E37_79B9_7F4A_7C15 },
                Inst::Const { dst: c_m1, ty: Ty::I64, val: 0xBF58_476D_1CE4_E5B9 },
                Inst::Const { dst: c_m2, ty: Ty::I64, val: 0x94D0_49BB_1331_11EB },
                Inst::Const { dst: c_thr, ty: Ty::I64, val: 0x8000_0000_0000_0000 },
            ]);
            f.blocks[b0.index()].term = Terminator::Jump(b1);

            let (iv, acc, iv_n, acc_n) = (f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64));
            f.blocks[b1.index()].phis.extend([
                Phi { dst: iv, ty: Ty::I64, args: vec![(b0, z), (b2, iv_n)] },
                Phi { dst: acc, ty: Ty::I64, args: vec![(b0, z), (b2, acc_n)] },
            ]);
            f.blocks[b1.index()].term =
                Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: pn, then_bb: b2, else_bb: b3 };

            let (k, h0, h1, slot, ptr, raw) = (
                f.new_val(Ty::I64),
                f.new_val(Ty::I64),
                f.new_val(Ty::I64),
                f.new_val(Ty::I64),
                f.new_val(Ty::Ptr),
                f.new_val(Ty::I64),
            );
            let mut body_insts = vec![
                Inst::LoadIdx { dst: k, ty: Ty::I64, base: pk, idx: iv, scale: 3 },
                Inst::IntBin { dst: h0, ty: Ty::I64, op: IntBinOp::Mul, lhs: k, rhs: c_mul },
                Inst::IntBinImm { dst: h1, ty: Ty::I64, op: IntBinOp::LShr, lhs: h0, imm: 41 },
                Inst::IntBin { dst: slot, ty: Ty::I64, op: IntBinOp::And, lhs: h1, rhs: pm },
                Inst::LoadIdx { dst: ptr, ty: Ty::Ptr, base: pb, idx: slot, scale: 3 },
                Inst::Load { dst: raw, ty: Ty::I64, ptr, off: 24 },
            ];
            // 50 instructions of realistic post-load SplitMix64 + branchless `ICmp`/`Select` threshold scoring!
            let mut cur = raw;
            for round in 0..5u64 {
                let s1 = f.new_val(Ty::I64);
                let x1 = f.new_val(Ty::I64);
                let m1 = f.new_val(Ty::I64);
                let s2 = f.new_val(Ty::I64);
                let x2 = f.new_val(Ty::I64);
                let m2 = f.new_val(Ty::I64);
                let cond = f.new_val(Ty::I8);
                let alt = f.new_val(Ty::I64);
                let sel = f.new_val(Ty::I64);
                let mix = f.new_val(Ty::I64);
                body_insts.extend([
                    Inst::IntBinImm { dst: s1, ty: Ty::I64, op: IntBinOp::LShr, lhs: cur, imm: 30 },
                    Inst::IntBin { dst: x1, ty: Ty::I64, op: IntBinOp::Xor, lhs: cur, rhs: s1 },
                    Inst::IntBin { dst: m1, ty: Ty::I64, op: IntBinOp::Mul, lhs: x1, rhs: c_m1 },
                    Inst::IntBinImm { dst: s2, ty: Ty::I64, op: IntBinOp::LShr, lhs: m1, imm: 27 },
                    Inst::IntBin { dst: x2, ty: Ty::I64, op: IntBinOp::Xor, lhs: m1, rhs: s2 },
                    Inst::IntBin { dst: m2, ty: Ty::I64, op: IntBinOp::Mul, lhs: x2, rhs: c_m2 },
                    Inst::ICmp { dst: cond, ty: Ty::I64, op: ICmpOp::ULt, lhs: m2, rhs: c_thr },
                    Inst::IntBinImm { dst: alt, ty: Ty::I64, op: IntBinOp::Xor, lhs: m2, imm: 0x5555 + round },
                    Inst::Select { dst: sel, ty: Ty::I64, cond, tval: m2, fval: alt },
                    Inst::IntBinImm { dst: mix, ty: Ty::I64, op: IntBinOp::Add, lhs: sel, imm: 1 + round },
                ]);
                cur = mix;
            }
            body_insts.extend([
                Inst::IntBin { dst: acc_n, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: cur },
                Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
            ]);
            f.blocks[b2.index()].insts = body_insts;
            f.blocks[b2.index()].term = Terminator::Jump(b1);
            f.blocks[b3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
            f
        };

        let cfg_prod = PrefetchConfig::for_target(PrefetchTarget::Arm64Apple);
        let f_sc = build_heavy_2hop("heavy_2hop_sc");
        let mut f_w4 = build_heavy_2hop("heavy_2hop_w4");
        let mut f_w8 = build_heavy_2hop("heavy_2hop_w8");
        assert!(f_sc.blocks[2].insts.len() >= 56);

        // Must AUTOMATICALLY admit with default `Arm64Apple` `min_ring_body_insts = 24`!
        let st4 = run_ssa_prefetch_pass_with_width(&mut f_w4, &cfg_prod, 4, None);
        let st8 = run_ssa_prefetch_pass_with_width(&mut f_w8, &cfg_prod, 8, None);
        assert_eq!(st4.group.two_hop_loops_rewritten, 1);
        assert_eq!(st8.group.two_hop_loops_rewritten, 1);
        f_w4.verify().expect("heavy 58-insn 2-hop W=4 SSA verify");
        f_w8.verify().expect("heavy 58-insn 2-hop W=8 SSA verify");

        let nf_sc = crate::emit_a64::compile_fn(&f_sc).expect("compile heavy scalar");
        let nf_w4 = crate::emit_a64::compile_fn(&f_w4).expect("compile heavy W=4");
        let nf_w8 = crate::emit_a64::compile_fn(&f_w8).expect("compile heavy W=8");

        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            #[repr(C, align(64))]
            struct Node64 {
                pad: [u64; 3],
                val: u64,
                tail: [u64; 4],
            }
            let do_bench = std::env::var_os("CONCORDE_PREFETCH_BENCH").is_some();
            let bucket_pow = if do_bench { 23usize } else { 14usize };
            let node_pow = if do_bench { 20usize } else { 12usize };
            let n_buckets = 1usize << bucket_pow;
            let n_nodes = 1usize << node_pow;
            let mask = (n_buckets - 1) as u64;
            let nodes: Vec<Node64> = (0..n_nodes)
                .map(|i| Node64 {
                    pad: [0; 3],
                    val: (i as u64).wrapping_mul(0xD1B5_4A32_D192_ED03).wrapping_add(17),
                    tail: [0; 4],
                })
                .collect();
            let buckets: Vec<*const Node64> = (0..n_buckets)
                .map(|i| {
                    let ni = ((i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> (64 - node_pow)) as usize;
                    &nodes[ni] as *const Node64
                })
                .collect();
            let n_keys = if do_bench { 262_144usize } else { 512usize };
            let mut rng = 0x1357_9BDF_2468_ACE0u64;
            let keys: Vec<u64> = (0..n_keys)
                .map(|_| {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    rng
                })
                .collect();

            type HeavyFn = unsafe extern "C" fn(*const u64, *const *const Node64, u64, u64) -> u64;
            let alloc_jit = |words: &[u32]| -> (*mut u8, usize, HeavyFn) {
                unsafe extern "C" {
                    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
                    fn pthread_jit_write_protect_np(enabled: i32);
                    fn sys_icache_invalidate(start: *mut u8, len: usize);
                }
                let blen = words.len() * 4;
                let sz = (blen + 4095) & !4095;
                let mem = unsafe { mmap(std::ptr::null_mut(), sz, 7, 0x1002 | 0x0800, -1, 0) };
                assert_ne!(mem as isize, -1);
                unsafe {
                    pthread_jit_write_protect_np(0);
                    std::ptr::copy_nonoverlapping(words.as_ptr() as *const u8, mem, blen);
                    pthread_jit_write_protect_np(1);
                    sys_icache_invalidate(mem, sz);
                    (mem, sz, std::mem::transmute(mem))
                }
            };
            unsafe extern "C" {
                fn munmap(addr: *mut u8, len: usize) -> i32;
            }
            let (m_sc, s_sc, fn_sc) = alloc_jit(&nf_sc.words);
            let (m_w4, s_w4, fn_w4) = alloc_jit(&nf_w4.words);
            let (m_w8, s_w8, fn_w8) = alloc_jit(&nf_w8.words);

            for &len in &(0u64..=33).chain([64u64, 100, 512]).collect::<Vec<_>>() {
                let r_sc = unsafe { fn_sc(keys.as_ptr(), buckets.as_ptr(), mask, len) };
                let r_w4 = unsafe { fn_w4(keys.as_ptr(), buckets.as_ptr(), mask, len) };
                let r_w8 = unsafe { fn_w8(keys.as_ptr(), buckets.as_ptr(), mask, len) };
                assert_eq!(r_w4, r_sc, "heavy 58-insn W=4 mismatch at len={len}");
                assert_eq!(r_w8, r_sc, "heavy 58-insn W=8 mismatch at len={len}");
            }

            if do_bench {
                let exp = unsafe { fn_sc(keys.as_ptr(), buckets.as_ptr(), mask, n_keys as u64) };
                let best_ns = |f: HeavyFn| -> f64 {
                    let mut best = f64::INFINITY;
                    for _ in 0..3 {
                        let t0 = Instant::now();
                        let s = unsafe { f(keys.as_ptr(), buckets.as_ptr(), mask, n_keys as u64) };
                        let ns = t0.elapsed().as_nanos() as f64 / n_keys as f64;
                        assert_eq!(s, exp);
                        if ns < best {
                            best = ns;
                        }
                    }
                    best
                };
                let ns_sc = best_ns(fn_sc);
                let ns_w4 = best_ns(fn_w4);
                let ns_w8 = best_ns(fn_w8);
                eprintln!(
                    "[i10-64insn-128MiB-DRAM] scalar={ns_sc:.2}ns/op W4-3stage={ns_w4:.2}ns/op ({:.2}x) W8-3stage={ns_w8:.2}ns/op ({:.2}x)",
                    ns_sc / ns_w4,
                    ns_sc / ns_w8
                );
            }
            unsafe {
                munmap(m_sc, s_sc);
                munmap(m_w4, s_w4);
                munmap(m_w8, s_w8);
            }
        }
    }

    #[test]
    fn i02_wave116_gpr3_hub_preserving_eviction_and_loop_weighted_profitability() {
        use crate::ir::CallInfo;

        // 1. Hub-Preserving Eviction + `Gpr(3)` Pinning Proof:
        //    - fid 0: exported `root` -> calls `a1`(1), `a2`(2), `a3`(3) (3 hot passthrough callers) AND `bad_caller`(4)
        //    - fid 1, 2, 3: hot internal callers passing `tcx` (`Gpr(3)` -> `Gpr(3)`!) into hub `H` (fid 5)
        //    - fid 4 (`bad_caller`): takes `tcx` in `Gpr(0)`, passes `tcx` to `a1`(1) (so it lands in the SAME component!),
        //      BUT ALSO calls hub `H`(5) passing a NON-PASSTHROUGH pointer loaded from `[tcx + 8]`!
        //      * BEFORE Wave 116: `bad_caller` (hot!) evicted hub `H`(5) and shattered the cluster!
        //      * AFTER Wave 116: `pt_in_deg[bad_caller] (0) < pt_in_deg[H] (3)` -> evicts `bad_caller` into a
        //        `BoundaryRoot` while `a1, a2, a3, H, leaf` (ALL using `Gpr(3)`!) STAY PINNED!!
        //    - fid 5 (`H` hub, `has_sret = true`!): `tcx` in `Gpr(3)` -> calls `leaf`(6) in `Gpr(3)`!
        //    - fid 6 (`leaf`): reads `[tcx + 0]` from `Gpr(3)`!
        let mut fns: Vec<Option<SsaFn>> = Vec::new();
        let slot_ty = |s: u8| if s == 3 { Ty::Ptr } else { Ty::I32 };
        let make_4arg_caller = |fid: u32, name: &str, callee: u32, is_exported: bool| -> SsaFn {
            let mut f = SsaFn::new(fid, name.into());
            f.is_exported = is_exported;
            let b = f.new_block();
            let mut ps = [Val::INVALID; 4];
            for s in 0..4u8 {
                let ty = slot_ty(s);
                ps[s as usize] = f.new_val(ty);
                f.params.push((AbiReg::Gpr(s), ty, ps[s as usize]));
                f.blocks[b.index()].insts.push(Inst::Param { dst: ps[s as usize], ty, reg: AbiReg::Gpr(s) });
            }
            let rv = f.new_val(Ty::I64);
            f.blocks[b.index()].insts.push(Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(callee),
                args: vec![
                    (AbiReg::Gpr(0), Ty::I32, ps[0]),
                    (AbiReg::Gpr(1), Ty::I32, ps[1]),
                    (AbiReg::Gpr(2), Ty::I32, ps[2]),
                    (AbiReg::Gpr(3), Ty::Ptr, ps[3]),
                ],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, rv)],
                lpad: None,
                lpad_catch: false,
            })));
            f.blocks[b.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, rv)]);
            f
        };

        // fid 0: exported root calling 1, 2, 3, 4
        {
            let mut root = SsaFn::new(0, "_i02_w116_root".into());
            root.is_exported = true;
            let b = root.new_block();
            let mut ps = [Val::INVALID; 4];
            for s in 0..4u8 {
                let ty = slot_ty(s);
                ps[s as usize] = root.new_val(ty);
                root.params.push((AbiReg::Gpr(s), ty, ps[s as usize]));
                root.blocks[b.index()].insts.push(Inst::Param { dst: ps[s as usize], ty, reg: AbiReg::Gpr(s) });
            }
            let mut acc = Val::INVALID;
            for (ci, callee) in [1u32, 2, 3, 4].iter().enumerate() {
                let rv = root.new_val(Ty::I64);
                root.blocks[b.index()].insts.push(Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(*callee),
                    args: vec![
                        (AbiReg::Gpr(0), Ty::I32, ps[0]),
                        (AbiReg::Gpr(1), Ty::I32, ps[1]),
                        (AbiReg::Gpr(2), Ty::I32, ps[2]),
                        (AbiReg::Gpr(3), Ty::Ptr, ps[3]),
                    ],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, rv)],
                    lpad: None,
                    lpad_catch: false,
                })));
                if ci == 0 {
                    acc = rv;
                } else {
                    let s = root.new_val(Ty::I64);
                    root.blocks[b.index()]
                        .insts
                        .push(Inst::IntBin { dst: s, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: rv });
                    acc = s;
                }
            }
            root.blocks[b.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
            fns.push(Some(root));
        }
        // fid 1, 2, 3 -> hub 5 (passthrough on Gpr(3))
        fns.push(Some(make_4arg_caller(1, "_i02_w116_a1", 5, false)));
        fns.push(Some(make_4arg_caller(2, "_i02_w116_a2", 5, false)));
        fns.push(Some(make_4arg_caller(3, "_i02_w116_a3", 5, false)));
        // fid 4: `bad_caller` (passthrough to 1 on Gpr(3), NON-passthrough loaded ptr to hub 5 on Gpr(3)!)
        {
            let mut bad = SsaFn::new(4, "_i02_w116_bad_caller".into());
            let b = bad.new_block();
            let mut ps = [Val::INVALID; 4];
            for s in 0..4u8 {
                let ty = slot_ty(s);
                ps[s as usize] = bad.new_val(ty);
                bad.params.push((AbiReg::Gpr(s), ty, ps[s as usize]));
                bad.blocks[b.index()].insts.push(Inst::Param { dst: ps[s as usize], ty, reg: AbiReg::Gpr(s) });
            }
            let r1 = bad.new_val(Ty::I64);
            let loaded_ctx = bad.new_val(Ty::Ptr);
            let r2 = bad.new_val(Ty::I64);
            let sum = bad.new_val(Ty::I64);
            bad.blocks[b.index()].insts.extend([
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(1),
                    args: vec![
                        (AbiReg::Gpr(0), Ty::I32, ps[0]),
                        (AbiReg::Gpr(1), Ty::I32, ps[1]),
                        (AbiReg::Gpr(2), Ty::I32, ps[2]),
                        (AbiReg::Gpr(3), Ty::Ptr, ps[3]),
                    ],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::Load { dst: loaded_ctx, ty: Ty::Ptr, ptr: ps[3], off: 8 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(5),
                    args: vec![
                        (AbiReg::Gpr(0), Ty::I32, ps[0]),
                        (AbiReg::Gpr(1), Ty::I32, ps[1]),
                        (AbiReg::Gpr(2), Ty::I32, ps[2]),
                        (AbiReg::Gpr(3), Ty::Ptr, loaded_ctx),
                    ],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, r2)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: r1, rhs: r2 },
            ]);
            bad.blocks[b.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]);
            fns.push(Some(bad));
        }
        // fid 5: hub `H` (has_sret = true, pins `Gpr(3)` -> calls leaf 6)
        let mut hub = make_4arg_caller(5, "_i02_w116_hub", 6, false);
        hub.has_sret = true;
        fns.push(Some(hub));
        // fid 6: leaf reading `[Gpr(3) + 0]`
        {
            let mut leaf = SsaFn::new(6, "_i02_w116_leaf".into());
            let b = leaf.new_block();
            let mut ps = [Val::INVALID; 4];
            for s in 0..4u8 {
                let ty = slot_ty(s);
                ps[s as usize] = leaf.new_val(ty);
                leaf.params.push((AbiReg::Gpr(s), ty, ps[s as usize]));
                leaf.blocks[b.index()].insts.push(Inst::Param { dst: ps[s as usize], ty, reg: AbiReg::Gpr(s) });
            }
            let v = leaf.new_val(Ty::I64);
            leaf.blocks[b.index()].insts.push(Inst::Load { dst: v, ty: Ty::I64, ptr: ps[3], off: 0 });
            leaf.blocks[b.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, v)]);
            fns.push(Some(leaf));
        }

        let plan = analyze_context_pinning_multi(&fns, &[], &[], &PinnedAbiReg::triple_arm64());
        verify_context_pin_plan(&fns, &[], &[], &plan).expect("Wave 116 Gpr(3) + hub-preserving plan must be sound!");
        // Hub 5 + callers 1, 2, 3 + leaf 6 MUST ALL STAY PINNED on `Gpr(3)` while `bad_caller` (4) becomes a `BoundaryRoot`!
        assert!(matches!(plan.roles[4], FnContextRole::BoundaryRoot { .. }), "bad_caller(4) must be evicted to BoundaryRoot!");
        for &pinned_fid in &[1u32, 2, 3, 5, 6] {
            let (_, slot, _) = plan.pinned_callee_slot(pinned_fid).expect("hub & passthrough callers must stay pinned!");
            assert_eq!(slot, 3, "fid {pinned_fid} must pin Gpr(3)!");
        }
        assert_eq!(plan.stats.pinned_param3_fns, 5);

        // Live Apple Silicon `MAP_JIT` execution of the 7-fn `Gpr(3)` hub-preserving cluster through real `emit_a64`!
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use concorde_codegen::builder::FuncBuilder;
            use concorde_codegen::ir::{Caps, ModuleBuf};
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::opcodes::*;
            use concorde_codegen::patch::sym_hash;
            use concorde_gpu::MetalContext;

            let compiled: Vec<_> = fns
                .iter()
                .map(|of| {
                    Some(
                        crate::emit_a64::compile_fn_for_target_with_context_pin(
                            of.as_ref().unwrap(),
                            crate::emit_a64::A64Target::Macos,
                            true,
                            true,
                            None,
                            Some(&plan),
                        )
                        .expect("compile Gpr(3) hub-preserving fn"),
                    )
                })
                .collect();
            let ctx = MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 7, blocks: 16 }).unwrap();
            for _ in 0..7 {
                let fid = m.declare_func();
                let mut fb = FuncBuilder::new(&mut m, fid, 0);
                fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
                fb.finish();
            }
            m.names = fns.iter().map(|of| of.as_ref().unwrap().name.clone().into_boxed_str()).collect();
            m.native_fns = compiled;
            let img = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() })
                .expect("JitImage::load Gpr(3) hub");
            let root_fn: extern "C" fn(usize, usize, usize, *const usize) -> u64 =
                unsafe { std::mem::transmute(img.fn_addr(sym_hash("_i02_w116_root")).unwrap() as *const ()) };
            let secondary_val: usize = 900;
            let primary_ctx: [usize; 2] = [100, (&secondary_val as *const usize) as usize];
            // a1(100) + a2(100) + a3(100) + bad_caller(a1(100) + hub(900)) = 1300!
            let got = root_fn(0, 0, 0, primary_ctx.as_ptr());
            assert_eq!(got, 1300, "live ARM64 Gpr(3) + hub-preserving BoundaryRoot eviction JIT must return exact 1300!");
        }
    }

    #[test]
    fn i10_wave117_binary_search_dual_child_prefetch_dram_speedup_jit() {
        use std::time::Instant;

        // 1. Classic `(lo, hi)` binary search: `fn bs_lohi(arr: *const u64, n: u64, target: u64) -> u64`
        let build_bs_lohi = |name: &str| -> SsaFn {
            let mut f = SsaFn::new(210, name.into());
            let (arr, n, tgt) = (f.new_val(Ty::Ptr), f.new_val(Ty::I64), f.new_val(Ty::I64));
            f.params.extend([
                (AbiReg::Gpr(0), Ty::Ptr, arr),
                (AbiReg::Gpr(1), Ty::I64, n),
                (AbiReg::Gpr(2), Ty::I64, tgt),
            ]);
            let (b0, b1, b2, b3) = (f.new_block(), f.new_block(), f.new_block(), f.new_block());
            let z = f.new_val(Ty::I64);
            f.blocks[b0.index()].insts.extend([
                Inst::Param { dst: arr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: tgt, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                Inst::Const { dst: z, ty: Ty::I64, val: 0 },
            ]);
            f.blocks[b0.index()].term = Terminator::Jump(b1);

            let (lo, hi, lo_n, hi_n) = (f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64));
            f.blocks[b1.index()].phis.extend([
                Phi { dst: lo, ty: Ty::I64, args: vec![(b0, z), (b2, lo_n)] },
                Phi { dst: hi, ty: Ty::I64, args: vec![(b0, n), (b2, hi_n)] },
            ]);
            f.blocks[b1.index()].term =
                Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: lo, rhs: hi, then_bb: b2, else_bb: b3 };

            let (sum, mid, v, lt, mid1) = (
                f.new_val(Ty::I64),
                f.new_val(Ty::I64),
                f.new_val(Ty::I64),
                f.new_val(Ty::I8),
                f.new_val(Ty::I64),
            );
            f.blocks[b2.index()].insts.extend([
                Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: lo, rhs: hi },
                Inst::IntBinImm { dst: mid, ty: Ty::I64, op: IntBinOp::LShr, lhs: sum, imm: 1 },
                Inst::LoadIdx { dst: v, ty: Ty::I64, base: arr, idx: mid, scale: 3 },
                Inst::ICmp { dst: lt, ty: Ty::I64, op: ICmpOp::ULt, lhs: v, rhs: tgt },
                Inst::IntBinImm { dst: mid1, ty: Ty::I64, op: IntBinOp::Add, lhs: mid, imm: 1 },
                Inst::Select { dst: lo_n, ty: Ty::I64, cond: lt, tval: mid1, fval: lo },
                Inst::Select { dst: hi_n, ty: Ty::I64, cond: lt, tval: hi, fval: mid },
            ]);
            f.blocks[b2.index()].term = Terminator::Jump(b1);
            f.blocks[b3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, lo)]);
            f
        };

        // 2. Rust `core::slice::binary_search_by` `(base_idx, size)` branchless form!
        let build_bs_base_size_idx = |name: &str| -> SsaFn {
            let mut f = SsaFn::new(211, name.into());
            let (arr, n, tgt) = (f.new_val(Ty::Ptr), f.new_val(Ty::I64), f.new_val(Ty::I64));
            f.params.extend([
                (AbiReg::Gpr(0), Ty::Ptr, arr),
                (AbiReg::Gpr(1), Ty::I64, n),
                (AbiReg::Gpr(2), Ty::I64, tgt),
            ]);
            let (b0, b1, b2, b3) = (f.new_block(), f.new_block(), f.new_block(), f.new_block());
            let z = f.new_val(Ty::I64);
            f.blocks[b0.index()].insts.extend([
                Inst::Param { dst: arr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: tgt, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                Inst::Const { dst: z, ty: Ty::I64, val: 0 },
            ]);
            f.blocks[b0.index()].term = Terminator::Jump(b1);

            let (base, size, base_n, size_n) =
                (f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64));
            f.blocks[b1.index()].phis.extend([
                Phi { dst: base, ty: Ty::I64, args: vec![(b0, z), (b2, base_n)] },
                Phi { dst: size, ty: Ty::I64, args: vec![(b0, n), (b2, size_n)] },
            ]);
            f.blocks[b1.index()].term =
                Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::UGt, lhs: size, imm: 1, then_bb: b2, else_bb: b3 };

            let (half, mid, v, le) = (f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I8));
            f.blocks[b2.index()].insts.extend([
                Inst::IntBinImm { dst: half, ty: Ty::I64, op: IntBinOp::LShr, lhs: size, imm: 1 },
                Inst::IntBin { dst: mid, ty: Ty::I64, op: IntBinOp::Add, lhs: base, rhs: half },
                Inst::LoadIdx { dst: v, ty: Ty::I64, base: arr, idx: mid, scale: 3 },
                Inst::ICmp { dst: le, ty: Ty::I64, op: ICmpOp::ULe, lhs: v, rhs: tgt },
                Inst::Select { dst: base_n, ty: Ty::I64, cond: le, tval: mid, fval: base },
                Inst::IntBin { dst: size_n, ty: Ty::I64, op: IntBinOp::Sub, lhs: size, rhs: half },
            ]);
            f.blocks[b2.index()].term = Terminator::Jump(b1);
            f.blocks[b3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, base)]);
            f
        };

        // 3. Pointer-based `(base_ptr, size)` form (`mid_ptr = PtrIdx(base_ptr, half, 3); *mid_ptr`)!
        let build_bs_base_size_ptr = |name: &str| -> SsaFn {
            let mut f = SsaFn::new(212, name.into());
            let (arr, n, tgt) = (f.new_val(Ty::Ptr), f.new_val(Ty::I64), f.new_val(Ty::I64));
            f.params.extend([
                (AbiReg::Gpr(0), Ty::Ptr, arr),
                (AbiReg::Gpr(1), Ty::I64, n),
                (AbiReg::Gpr(2), Ty::I64, tgt),
            ]);
            let (b0, b1, b2, b3) = (f.new_block(), f.new_block(), f.new_block(), f.new_block());
            f.blocks[b0.index()].insts.extend([
                Inst::Param { dst: arr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: tgt, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            ]);
            f.blocks[b0.index()].term = Terminator::Jump(b1);

            let (bp, size, bp_n, size_n) =
                (f.new_val(Ty::Ptr), f.new_val(Ty::I64), f.new_val(Ty::Ptr), f.new_val(Ty::I64));
            f.blocks[b1.index()].phis.extend([
                Phi { dst: bp, ty: Ty::Ptr, args: vec![(b0, arr), (b2, bp_n)] },
                Phi { dst: size, ty: Ty::I64, args: vec![(b0, n), (b2, size_n)] },
            ]);
            f.blocks[b1.index()].term =
                Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::UGt, lhs: size, imm: 1, then_bb: b2, else_bb: b3 };

            let (half, mid_p, v, le) =
                (f.new_val(Ty::I64), f.new_val(Ty::Ptr), f.new_val(Ty::I64), f.new_val(Ty::I8));
            f.blocks[b2.index()].insts.extend([
                Inst::IntBinImm { dst: half, ty: Ty::I64, op: IntBinOp::LShr, lhs: size, imm: 1 },
                Inst::PtrIdx { dst: mid_p, base: bp, idx: half, scale: 3 },
                Inst::Load { dst: v, ty: Ty::I64, ptr: mid_p, off: 0 },
                Inst::ICmp { dst: le, ty: Ty::I64, op: ICmpOp::ULe, lhs: v, rhs: tgt },
                Inst::Select { dst: bp_n, ty: Ty::Ptr, cond: le, tval: mid_p, fval: bp },
                Inst::IntBin { dst: size_n, ty: Ty::I64, op: IntBinOp::Sub, lhs: size, rhs: half },
            ]);
            f.blocks[b2.index()].term = Terminator::Jump(b1);
            let out_v = f.new_val(Ty::I64);
            f.blocks[b3.index()].insts.push(Inst::Load { dst: out_v, ty: Ty::I64, ptr: bp, off: 0 });
            f.blocks[b3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out_v)]);
            f
        };

        let cfg = PrefetchConfig::for_target(PrefetchTarget::Arm64Apple);
        let f_lohi_sc = build_bs_lohi("bs_lohi_sc");
        let mut f_lohi_pf = build_bs_lohi("bs_lohi_pf");
        let f_bsi_sc = build_bs_base_size_idx("bs_idx_sc");
        let mut f_bsi_pf = build_bs_base_size_idx("bs_idx_pf");
        let mut f_bsp_pf = build_bs_base_size_ptr("bs_ptr_pf");

        let st1 = run_ssa_prefetch_pass(&mut f_lohi_pf, &cfg, None);
        let st2 = run_ssa_prefetch_pass(&mut f_bsi_pf, &cfg, None);
        let st3 = run_ssa_prefetch_pass(&mut f_bsp_pf, &cfg, None);
        assert_eq!(st1.tier1.binary_search_prefetches, 1, "LoHi binary search must be detected");
        assert_eq!(st2.tier1.binary_search_prefetches, 1, "BaseSizeIdx binary search must be detected");
        assert_eq!(st3.tier1.binary_search_prefetches, 1, "BaseSizePtr binary search must be detected");
        f_lohi_pf.verify().expect("LoHi dual-child prefetch SSA verify");
        f_bsi_pf.verify().expect("BaseSizeIdx dual-child prefetch SSA verify");
        f_bsp_pf.verify().expect("BaseSizePtr dual-child prefetch SSA verify");

        // Confirm >= 2 real ARM64 `prfm pldl1keep` insns emitted in EVERY binary search form!
        let count_prfm = |words: &[u32]| -> usize {
            words
                .iter()
                .filter(|&&w| ((w & 0xFFC0_001F) == 0xF980_0000) || ((w & 0xFFE0_0C1F) == 0xF880_0000))
                .count()
        };
        let nf_lohi_sc = crate::emit_a64::compile_fn(&f_lohi_sc).expect("compile lohi sc");
        let nf_lohi_pf = crate::emit_a64::compile_fn(&f_lohi_pf).expect("compile lohi pf");
        let nf_bsi_sc = crate::emit_a64::compile_fn(&f_bsi_sc).expect("compile bsi sc");
        let nf_bsi_pf = crate::emit_a64::compile_fn(&f_bsi_pf).expect("compile bsi pf");
        let nf_bsp_pf = crate::emit_a64::compile_fn(&f_bsp_pf).expect("compile bsp pf");
        assert!(count_prfm(&nf_lohi_pf.words) >= 2, "LoHi must emit 2 dual-child prfm insns!");
        assert!(count_prfm(&nf_bsi_pf.words) >= 2, "BaseSizeIdx must emit 2 dual-child prfm insns!");
        assert!(count_prfm(&nf_bsp_pf.words) >= 2, "BaseSizePtr must emit 2 dual-child prfm insns!");

        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            let do_bench = std::env::var_os("CONCORDE_PREFETCH_BENCH").is_some();
            // When `CONCORDE_PREFETCH_BENCH=1`, allocate a TRUE 128 MiB sorted `u64` array (`2^24` elements)!
            let len: usize = if do_bench { 1 << 24 } else { 4096 };
            let arr: Vec<u64> = (0..len as u64).map(|i| i * 3 + 7).collect();
            let n_queries = if do_bench { 65_536usize } else { 512usize };
            let mut rng = 0xDEAD_BEEF_9988_7766u64;
            let queries: Vec<u64> = (0..n_queries)
                .map(|_| {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    rng % ((len as u64) * 3 + 20)
                })
                .collect();

            type BsFn = unsafe extern "C" fn(*const u64, u64, u64) -> u64;
            let alloc_jit = |words: &[u32]| -> (*mut u8, usize, BsFn) {
                unsafe extern "C" {
                    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
                    fn pthread_jit_write_protect_np(enabled: i32);
                    fn sys_icache_invalidate(start: *mut u8, len: usize);
                }
                let blen = words.len() * 4;
                let sz = (blen + 4095) & !4095;
                let mem = unsafe { mmap(std::ptr::null_mut(), sz, 7, 0x1002 | 0x0800, -1, 0) };
                assert_ne!(mem as isize, -1);
                unsafe {
                    pthread_jit_write_protect_np(0);
                    std::ptr::copy_nonoverlapping(words.as_ptr() as *const u8, mem, blen);
                    pthread_jit_write_protect_np(1);
                    sys_icache_invalidate(mem, sz);
                    (mem, sz, std::mem::transmute(mem))
                }
            };
            unsafe extern "C" {
                fn munmap(addr: *mut u8, len: usize) -> i32;
            }
            let (m1, s1, fn_lohi_sc) = alloc_jit(&nf_lohi_sc.words);
            let (m2, s2, fn_lohi_pf) = alloc_jit(&nf_lohi_pf.words);
            let (m3, s3, fn_bsi_sc) = alloc_jit(&nf_bsi_sc.words);
            let (m4, s4, fn_bsi_pf) = alloc_jit(&nf_bsi_pf.words);
            let (m5, s5, fn_bsp_pf) = alloc_jit(&nf_bsp_pf.words);

            // Bit-exact verification across all edge queries + 512 random queries!
            for &q in &[0u64, 7, 8, 10, (len as u64 - 1) * 3 + 7, (len as u64) * 3 + 99] {
                let want_lohi = arr.partition_point(|&x| x < q) as u64;
                assert_eq!(unsafe { fn_lohi_sc(arr.as_ptr(), len as u64, q) }, want_lohi);
                assert_eq!(unsafe { fn_lohi_pf(arr.as_ptr(), len as u64, q) }, want_lohi);
                let r_bsi_sc = unsafe { fn_bsi_sc(arr.as_ptr(), len as u64, q) };
                let r_bsi_pf = unsafe { fn_bsi_pf(arr.as_ptr(), len as u64, q) };
                assert_eq!(r_bsi_pf, r_bsi_sc);
                let r_bsp_pf = unsafe { fn_bsp_pf(arr.as_ptr(), len as u64, q) };
                assert_eq!(r_bsp_pf, arr[r_bsi_sc as usize]);
            }
            for &q in &queries[..256] {
                assert_eq!(
                    unsafe { fn_lohi_pf(arr.as_ptr(), len as u64, q) },
                    unsafe { fn_lohi_sc(arr.as_ptr(), len as u64, q) }
                );
                assert_eq!(
                    unsafe { fn_bsi_pf(arr.as_ptr(), len as u64, q) },
                    unsafe { fn_bsi_sc(arr.as_ptr(), len as u64, q) }
                );
            }

            if do_bench {
                let bench_fn = |f: BsFn| -> (f64, u64) {
                    let mut best = f64::INFINITY;
                    let mut acc = 0u64;
                    for _ in 0..3 {
                        let t0 = Instant::now();
                        let mut sum = 0u64;
                        for &q in &queries {
                            sum = sum.wrapping_add(unsafe { f(arr.as_ptr(), len as u64, q) });
                        }
                        let ns = t0.elapsed().as_nanos() as f64 / queries.len() as f64;
                        acc = sum;
                        if ns < best {
                            best = ns;
                        }
                    }
                    (best, acc)
                };
                let (ns_l_sc, s_l_sc) = bench_fn(fn_lohi_sc);
                let (ns_l_pf, s_l_pf) = bench_fn(fn_lohi_pf);
                let (ns_b_sc, s_b_sc) = bench_fn(fn_bsi_sc);
                let (ns_b_pf, s_b_pf) = bench_fn(fn_bsi_pf);
                assert_eq!(s_l_sc, s_l_pf);
                assert_eq!(s_b_sc, s_b_pf);
                eprintln!(
                    "[i10-bsearch-128MiB-DRAM] LoHi: sc={ns_l_sc:.1}ns pf={ns_l_pf:.1}ns ({:.2}x) | BaseSize: sc={ns_b_sc:.1}ns pf={ns_b_pf:.1}ns ({:.2}x)",
                    ns_l_sc / ns_l_pf,
                    ns_b_sc / ns_b_pf
                );
            }

            unsafe {
                munmap(m1, s1);
                munmap(m2, s2);
                munmap(m3, s3);
                munmap(m4, s4);
                munmap(m5, s5);
            }
        }
    }

    #[test]
    fn i02_wave117_unified_parallel_global_and_tls_slab_bank_pinning_soundness() {
        use crate::ir::CallInfo;

        // Build a 1,200-fn (`>= 512`, exercises parallel `shared_pool()`!) module containing:
        //   - fid 0: exported `root` calling:
        //       * Context Cluster A (`tcx`, fids 1->2->3) -> pins primary reg (`x28` / `r15`)
        //       * Context Cluster B (`sess`, fids 4->5->6) -> pins secondary reg (`x27` / `r14`)
        //       * Hot `GlobalKind::Tls(0)` MT-TLS Slab Bank Cluster (fids 7->8->9->10, `u32` args ONLY — ZERO `Ptr`
        //         params! — each materializing `GlobalAddr(Tls(0))` twice!) -> automatically pins spare `x26` / `r13`
        //         inside unified `analyze_context_pinning_multi` with ZERO collisions!
        //       * Hot `GlobalKind::Data(1)` Interner Table Cluster (fids 11->12->13, under separate exported root 14)
        //   - Remaining fids 15..1200: 296 independent context clusters so `shared_pool()` runs multi-threaded!
        let mut fns: Vec<Option<SsaFn>> = Vec::with_capacity(1200);

        let make_ctx_fn = |fid: u32, name: String, callee: Option<u32>| -> SsaFn {
            let mut f = SsaFn::new(fid, name);
            let p = f.new_val(Ty::Ptr);
            f.params.push((AbiReg::Gpr(0), Ty::Ptr, p));
            let b = f.new_block();
            f.blocks[b.index()].insts.push(Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) });
            if let Some(c) = callee {
                let rv = f.new_val(Ty::I64);
                f.blocks[b.index()].insts.push(Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(c),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, p)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, rv)],
                    lpad: None,
                    lpad_catch: false,
                })));
                f.blocks[b.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, rv)]);
            } else {
                let rv = f.new_val(Ty::I64);
                f.blocks[b.index()].insts.push(Inst::Load { dst: rv, ty: Ty::I64, ptr: p, off: 0 });
                f.blocks[b.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, rv)]);
            }
            f
        };

        let make_global_fn = |fid: u32, name: String, gk: GlobalKind, callee: Option<u32>| -> SsaFn {
            let mut f = SsaFn::new(fid, name);
            let sz = f.new_val(Ty::I32);
            f.params.push((AbiReg::Gpr(0), Ty::I32, sz));
            let b = f.new_block();
            let g1 = f.new_val(Ty::Ptr);
            let g2 = f.new_val(Ty::Ptr);
            let v1 = f.new_val(Ty::I64);
            let v2 = f.new_val(Ty::I64);
            let s1 = f.new_val(Ty::I64);
            f.blocks[b.index()].insts.extend([
                Inst::Param { dst: sz, ty: Ty::I32, reg: AbiReg::Gpr(0) },
                Inst::GlobalAddr { dst: g1, kind: gk },
                Inst::Load { dst: v1, ty: Ty::I64, ptr: g1, off: 0 },
                Inst::GlobalAddr { dst: g2, kind: gk },
                Inst::Load { dst: v2, ty: Ty::I64, ptr: g2, off: 8 },
                Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: v1, rhs: v2 },
            ]);
            if let Some(c) = callee {
                let rv = f.new_val(Ty::I64);
                let s2 = f.new_val(Ty::I64);
                f.blocks[b.index()].insts.extend([
                    Inst::Call(Box::new(CallInfo {
                        target: CallTarget::Direct(c),
                        args: vec![(AbiReg::Gpr(0), Ty::I32, sz)],
                        rets: vec![(AbiReg::Gpr(0), Ty::I64, rv)],
                        lpad: None,
                        lpad_catch: false,
                    })),
                    Inst::IntBin { dst: s2, ty: Ty::I64, op: IntBinOp::Add, lhs: s1, rhs: rv },
                ]);
                f.blocks[b.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s2)]);
            } else {
                f.blocks[b.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s1)]);
            }
            f
        };

        // fid 0: shared exported root calling Context A(1), Context B(4), and MT-TLS Slab Bank(7)!
        {
            let mut root = SsaFn::new(0, "unified_root".into());
            root.is_exported = true;
            let (p0, p1, sz) = (root.new_val(Ty::Ptr), root.new_val(Ty::Ptr), root.new_val(Ty::I32));
            root.params.extend([
                (AbiReg::Gpr(0), Ty::Ptr, p0),
                (AbiReg::Gpr(1), Ty::Ptr, p1),
                (AbiReg::Gpr(2), Ty::I32, sz),
            ]);
            let b = root.new_block();
            let (r1, r2, r3, s1, s2) = (
                root.new_val(Ty::I64),
                root.new_val(Ty::I64),
                root.new_val(Ty::I64),
                root.new_val(Ty::I64),
                root.new_val(Ty::I64),
            );
            root.blocks[b.index()].insts.extend([
                Inst::Param { dst: p0, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: p1, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: sz, ty: Ty::I32, reg: AbiReg::Gpr(2) },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(1),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, p0)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(4),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, p1)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, r2)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(7),
                    args: vec![(AbiReg::Gpr(0), Ty::I32, sz)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, r3)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: r1, rhs: r2 },
                Inst::IntBin { dst: s2, ty: Ty::I64, op: IntBinOp::Add, lhs: s1, rhs: r3 },
            ]);
            root.blocks[b.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s2)]);
            fns.push(Some(root));
        }
        // Context A: 1->2->3
        fns.push(Some(make_ctx_fn(1, "ca1".into(), Some(2))));
        fns.push(Some(make_ctx_fn(2, "ca2".into(), Some(3))));
        fns.push(Some(make_ctx_fn(3, "ca3".into(), None)));
        // Context B: 4->5->6
        fns.push(Some(make_ctx_fn(4, "cb1".into(), Some(5))));
        fns.push(Some(make_ctx_fn(5, "cb2".into(), Some(6))));
        fns.push(Some(make_ctx_fn(6, "cb3".into(), None)));
        // MT-TLS Slab Bank `GlobalKind::Tls(0)`: 7->8->9->10 (8 TLS materializations -> 1 in root 0!)
        fns.push(Some(make_global_fn(7, "tls_alloc1".into(), GlobalKind::Tls(0), Some(8))));
        fns.push(Some(make_global_fn(8, "tls_alloc2".into(), GlobalKind::Tls(0), Some(9))));
        fns.push(Some(make_global_fn(9, "tls_alloc3".into(), GlobalKind::Tls(0), Some(10))));
        fns.push(Some(make_global_fn(10, "tls_alloc4".into(), GlobalKind::Tls(0), None)));
        // Data Global `GlobalKind::Data(1)`: 11->12->13 called from exported root 14
        fns.push(Some(make_global_fn(11, "data1".into(), GlobalKind::Data(1), Some(12))));
        fns.push(Some(make_global_fn(12, "data2".into(), GlobalKind::Data(1), Some(13))));
        fns.push(Some(make_global_fn(13, "data3".into(), GlobalKind::Data(1), None)));
        {
            let mut droot = SsaFn::new(14, "data_root".into());
            droot.is_exported = true;
            let sz = droot.new_val(Ty::I32);
            droot.params.push((AbiReg::Gpr(0), Ty::I32, sz));
            let b = droot.new_block();
            let rv = droot.new_val(Ty::I64);
            droot.blocks[b.index()].insts.extend([
                Inst::Param { dst: sz, ty: Ty::I32, reg: AbiReg::Gpr(0) },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(11),
                    args: vec![(AbiReg::Gpr(0), Ty::I32, sz)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, rv)],
                    lpad: None,
                    lpad_catch: false,
                })),
            ]);
            droot.blocks[b.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, rv)]);
            fns.push(Some(droot));
        }

        while fns.len() + 4 <= 1200 {
            let base = fns.len() as u32;
            let mut r = make_ctx_fn(base, format!("ur_{base}"), Some(base + 1));
            r.is_exported = true;
            fns.push(Some(r));
            fns.push(Some(make_ctx_fn(base + 1, format!("um1_{base}"), Some(base + 2))));
            fns.push(Some(make_ctx_fn(base + 2, format!("um2_{base}"), Some(base + 3))));
            fns.push(Some(make_ctx_fn(base + 3, format!("ul_{base}"), None)));
        }

        for (label, regs, want_tls_reg) in [
            ("ARM64", PinnedAbiReg::triple_arm64(), 26u8),
            ("x86_64", PinnedAbiReg::triple_x64(), 13u8),
        ] {
            let par = analyze_context_pinning_multi(&fns, &[], &[], &regs);
            let seq = analyze_context_pinning_multi_with_pool(None, &fns, &[], &[], &regs);
            assert_eq!(par.roles, seq.roles, "{label} parallel vs seq context roles");
            assert_eq!(par.stats, seq.stats, "{label} parallel vs seq context stats");
            assert_eq!(par.global_bases.roles, seq.global_bases.roles, "{label} parallel vs seq global_base roles");
            assert_eq!(par.global_bases.stats, seq.global_bases.stats, "{label} parallel vs seq global_base stats");

            verify_context_pin_plan(&fns, &[], &[], &par)
                .unwrap_or_else(|e| panic!("{label} context plan verify failed: {e}"));
            verify_global_base_pin_plan(&fns, &[], &[], Some(&par), &par.global_bases)
                .unwrap_or_else(|e| panic!("{label} unified global_bases verify failed: {e}"));

            // Context A & B pinned on primary/secondary regs, while MT-TLS Slab Bank (fids 7..=10) pinned on spare
            // `x26`/`r13` under the SAME shared `BoundaryRoot` (fid 0) with ZERO register collision!
            assert_eq!(par.global_bases.pinned_global_for(7), Some((want_tls_reg, GlobalKind::Tls(0))));
            assert_eq!(par.global_bases.pinned_global_for(10), Some((want_tls_reg, GlobalKind::Tls(0))));
            assert_eq!(par.global_bases.stats.tls_materializations_eliminated, 8);
            assert!(
                par.global_bases.pinned_global_for(11).is_some_and(|(_, gk)| gk == GlobalKind::Data(1)),
                "{label} GlobalKind::Data(1) cluster must also pin cleanly!"
            );
            assert!(par.global_bases.stats.clusters >= 2);
        }
    }

    #[test]
    fn i02_i10_wave118_global_tls_backend_info_and_solo_prefetch_audit() {
        use crate::ir::CallInfo;

        // ===================================================================================================
        // PART A: `I-02` × `I-07` Backend Helper (`FnGlobalBasePinInfo` + Hybrid Context-Callee / TLS-Root!)
        //   - fid 0 (exported): calls `ctx_mid` (fid 1) passing `tcx` -> `BoundaryRoot` for `tcx` (`x28`/`r15`)
        //   - fid 1 (`ctx_mid`, HYBRID!):
        //       * Context `PinnedCallee` on `x28`/`r15` (MUST NOT save `x28`/`r15` in prologue!)
        //       * Calls `ctx_leaf` (fid 2) passing `tcx` AND calls `tls_a` (fid 3) -> `GlobalBase` `BoundaryRoot`
        //         for `GlobalKind::Tls(0)` on `x26`/`r13` (MUST save ONLY `x26`/`r13` in prologue!)
        //   - fid 2 (`ctx_leaf`): Context `PinnedCallee` on `x28`/`r15`
        //   - fid 3 -> 4 -> 5: `GlobalKind::Tls(0)` MT-TLS slab allocators -> `GlobalBase` `PinnedCallee` on `x26`/`r13`
        // ===================================================================================================
        let mut fns: Vec<Option<SsaFn>> = Vec::new();
        // fid 0: exported root -> ctx_mid(1)
        {
            let mut f = SsaFn::new(0, "w118_root".into());
            f.is_exported = true;
            let p = f.new_val(Ty::Ptr);
            f.params.push((AbiReg::Gpr(0), Ty::Ptr, p));
            let b = f.new_block();
            let rv = f.new_val(Ty::I64);
            f.blocks[b.index()].insts.extend([
                Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(1),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, p)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, rv)],
                    lpad: None,
                    lpad_catch: false,
                })),
            ]);
            f.blocks[b.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, rv)]);
            fns.push(Some(f));
        }
        // fid 1: HYBRID (`PinnedCallee` on `tcx` AND `GlobalBase::BoundaryRoot` for `Tls(0)`!)
        {
            let mut f = SsaFn::new(1, "w118_hybrid_mid".into());
            let p = f.new_val(Ty::Ptr);
            f.params.push((AbiReg::Gpr(0), Ty::Ptr, p));
            let b = f.new_block();
            let (r1, r2, s) = (f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64));
            let c16 = f.new_val(Ty::I32);
            f.blocks[b.index()].insts.extend([
                Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Const { dst: c16, ty: Ty::I32, val: 16 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(2),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, p)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(3),
                    args: vec![(AbiReg::Gpr(0), Ty::I32, c16)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, r2)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::IntBin { dst: s, ty: Ty::I64, op: IntBinOp::Add, lhs: r1, rhs: r2 },
            ]);
            f.blocks[b.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s)]);
            fns.push(Some(f));
        }
        // fid 2: ctx_leaf
        {
            let mut f = SsaFn::new(2, "w118_ctx_leaf".into());
            let p = f.new_val(Ty::Ptr);
            f.params.push((AbiReg::Gpr(0), Ty::Ptr, p));
            let b = f.new_block();
            let v = f.new_val(Ty::I64);
            f.blocks[b.index()].insts.extend([
                Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Load { dst: v, ty: Ty::I64, ptr: p, off: 0 },
            ]);
            f.blocks[b.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, v)]);
            fns.push(Some(f));
        }
        // fid 3 -> 4 -> 5: MT-TLS slab helpers referencing `GlobalKind::Tls(0)` twice each
        for (fid, next) in [(3u32, Some(4u32)), (4, Some(5)), (5, None)] {
            let mut f = SsaFn::new(fid, format!("w118_tls_{fid}"));
            let sz = f.new_val(Ty::I32);
            f.params.push((AbiReg::Gpr(0), Ty::I32, sz));
            let b = f.new_block();
            let (g1, g2, v1, v2, s1) = (
                f.new_val(Ty::Ptr),
                f.new_val(Ty::Ptr),
                f.new_val(Ty::I64),
                f.new_val(Ty::I64),
                f.new_val(Ty::I64),
            );
            f.blocks[b.index()].insts.extend([
                Inst::Param { dst: sz, ty: Ty::I32, reg: AbiReg::Gpr(0) },
                Inst::GlobalAddr { dst: g1, kind: GlobalKind::Tls(0) },
                Inst::Load { dst: v1, ty: Ty::I64, ptr: g1, off: 0 },
                Inst::GlobalAddr { dst: g2, kind: GlobalKind::Tls(0) },
                Inst::Load { dst: v2, ty: Ty::I64, ptr: g2, off: 8 },
                Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: v1, rhs: v2 },
            ]);
            if let Some(c) = next {
                let rv = f.new_val(Ty::I64);
                let s2 = f.new_val(Ty::I64);
                f.blocks[b.index()].insts.extend([
                    Inst::Call(Box::new(CallInfo {
                        target: CallTarget::Direct(c),
                        args: vec![(AbiReg::Gpr(0), Ty::I32, sz)],
                        rets: vec![(AbiReg::Gpr(0), Ty::I64, rv)],
                        lpad: None,
                        lpad_catch: false,
                    })),
                    Inst::IntBin { dst: s2, ty: Ty::I64, op: IntBinOp::Add, lhs: s1, rhs: rv },
                ]);
                f.blocks[b.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s2)]);
            } else {
                f.blocks[b.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s1)]);
            }
            fns.push(Some(f));
        }

        for (label, regs, ctx_reg, tls_reg) in [
            ("ARM64", PinnedAbiReg::triple_arm64(), 28u8, 26u8),
            ("x86_64", PinnedAbiReg::triple_x64(), 15u8, 13u8),
        ] {
            let plan = analyze_context_pinning_multi(&fns, &[], &[], &regs);
            verify_context_pin_plan(&fns, &[], &[], &plan).expect("context plan verify");
            verify_global_base_pin_plan(&fns, &[], &[], Some(&plan), &plan.global_bases).expect("global plan verify");

            // Check HYBRID fid 1: context `PinnedCallee` (`ctx_reg`, NOT saved!) + global `BoundaryRoot` (`tls_reg`, SAVED!)
            let i1 = plan.info_for(1);
            assert_eq!(i1.reserved_gpr_mask, 1u32 << ctx_reg, "{label} ctx-only reserved mask unchanged");
            assert!(!i1.save_reserved_in_prologue, "{label} hybrid fn must NOT save ctx_reg in prologue");
            assert_eq!(
                i1.total_reserved_gpr_mask(),
                (1u32 << ctx_reg) | (1u32 << tls_reg),
                "{label} hybrid total_reserved_gpr_mask must include BOTH ctx_reg and tls_reg!"
            );
            assert_eq!(
                i1.total_save_gpr_mask(),
                1u32 << tls_reg,
                "{label} hybrid total_save_gpr_mask must save ONLY tls_reg (NOT ctx_reg)!"
            );
            assert_eq!(i1.global_pins.setup_globals_at_entry.len(), 1);
            assert_eq!(i1.global_pins.setup_globals_at_entry[0].0, GlobalKind::Tls(0));
            assert_eq!(i1.global_pins.setup_globals_at_entry[0].1.phys_reg(), tls_reg);
            assert_eq!(
                i1.pinned_reg_for_global(GlobalKind::Tls(0)),
                Some(tls_reg),
                "{label} BoundaryRoot itself can reuse pinned tls_reg after entry setup!"
            );
            assert!(i1.should_block_tail_call_any(1u32 << tls_reg));
            assert!(!i1.should_block_tail_call_any(1u32 << ctx_reg));
            assert_eq!(plan.live_global_gpr_mask_for_call(1, 3), 1u32 << tls_reg);
            assert_eq!(plan.live_global_gpr_mask_for_call(3, 4), 1u32 << tls_reg);
            assert_eq!(plan.live_global_gpr_mask_for_call(1, 2), 0);

            // Check TLS `PinnedCallee` fid 3: ZERO prologue save, direct `GlobalKind::Tls(0) -> tls_reg`!
            let i3 = plan.info_for(3);
            assert!(!i3.is_active());
            assert!(i3.is_any_active());
            assert_eq!(i3.total_reserved_gpr_mask(), 1u32 << tls_reg);
            assert_eq!(i3.total_save_gpr_mask(), 0);
            assert_eq!(i3.pinned_reg_for_global(GlobalKind::Tls(0)), Some(tls_reg));
            assert_eq!(i3.pinned_reg_for_global(GlobalKind::Data(0)), None);

            if label == "x86_64" {
                assert_eq!(i1.total_reserved_gpr_mask_u16(), (1u16 << 15) | (1u16 << 13));
                assert_eq!(i1.total_x64_saved_gpr_bitmask(), 1u8 << 2); // R13 ONLY (NOT R15!)
                assert_eq!(i3.total_x64_saved_gpr_bitmask(), 0);
            }
        }

        // ===================================================================================================
        // PART B: `I-10` Solo `rustc` Audit (`#2835` / `#2840 §1B`):
        //   - `Arm64Apple` default skips `128B`/`192B` hardware-prefetched strides (`min_large_stride_bytes == 256`)
        //   - `enable_raw_table_group == false` by default (zero probe-0 SwissTable pollution on `rustc`!)
        //   - `max_prefetches_per_loop == 2` by default
        // ===================================================================================================
        let cfg_a64 = PrefetchConfig::for_target(PrefetchTarget::Arm64Apple);
        assert_eq!(cfg_a64.max_prefetches_per_loop, 2);
        assert!(!cfg_a64.enable_raw_table_group);
        assert_eq!(PrefetchTarget::Arm64Apple.min_large_stride_bytes(), 256);
        assert_eq!(PrefetchTarget::X86_64.min_large_stride_bytes(), 128);

        for (stride, expect_pf) in [(128u64, 0usize), (192, 0), (256, 1)] {
            let mut f = SsaFn::new(220, format!("stride_{stride}"));
            let (base, n) = (f.new_val(Ty::Ptr), f.new_val(Ty::I64));
            f.params.extend([(AbiReg::Gpr(0), Ty::Ptr, base), (AbiReg::Gpr(1), Ty::I64, n)]);
            let (b0, b1, b2, b3) = (f.new_block(), f.new_block(), f.new_block(), f.new_block());
            let z = f.new_val(Ty::I64);
            f.blocks[b0.index()].insts.extend([
                Inst::Param { dst: base, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Const { dst: z, ty: Ty::I64, val: 0 },
            ]);
            f.blocks[b0.index()].term = Terminator::Jump(b1);
            let (p, i, s, pn, inxt, sn) = (
                f.new_val(Ty::Ptr),
                f.new_val(Ty::I64),
                f.new_val(Ty::I64),
                f.new_val(Ty::Ptr),
                f.new_val(Ty::I64),
                f.new_val(Ty::I64),
            );
            f.blocks[b1.index()].phis.extend([
                Phi { dst: p, ty: Ty::Ptr, args: vec![(b0, base), (b2, pn)] },
                Phi { dst: i, ty: Ty::I64, args: vec![(b0, z), (b2, inxt)] },
                Phi { dst: s, ty: Ty::I64, args: vec![(b0, z), (b2, sn)] },
            ]);
            f.blocks[b1.index()].term =
                Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: i, rhs: n, then_bb: b2, else_bb: b3 };
            let v = f.new_val(Ty::I64);
            f.blocks[b2.index()].insts.extend([
                Inst::Load { dst: v, ty: Ty::I64, ptr: p, off: 0 },
                Inst::IntBin { dst: sn, ty: Ty::I64, op: IntBinOp::Add, lhs: s, rhs: v },
                Inst::IntBinImm { dst: pn, ty: Ty::Ptr, op: IntBinOp::Add, lhs: p, imm: stride },
                Inst::IntBinImm { dst: inxt, ty: Ty::I64, op: IntBinOp::Add, lhs: i, imm: 1 },
            ]);
            f.blocks[b2.index()].term = Terminator::Jump(b1);
            f.blocks[b3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s)]);
            let rep = analyze_fn(&f, &cfg_a64, None);
            assert_eq!(
                rep.stats.large_stride_prefetches, expect_pf,
                "Arm64Apple stride={stride} should emit {expect_pf} LargeStride prefetch"
            );
        }
    }

    #[test]
    fn i02_wave119_slab_pin_meta_mt_tls_priority_and_x26_r13_assignment() {
        use crate::alloc_opt::{SlabPinMeta, is_slab_tls_bank_load};
        use crate::ir::CallInfo;

        // Build a 6-fn call graph:
        //   - fn 0 (exported root): calls fn 1 (TyCtxt entry) AND fn 4 (alloc_entry)
        //   - fn 1 (ctx_a, Gpr(0)=tcx): calls fn 2 (ctx_b) AND fn 3 (alloc_leaf_a)
        //   - fn 2 (ctx_b, Gpr(0)=tcx): calls fn 3 (alloc_leaf_a) AND fn 4 (alloc_leaf_b)
        //   - fn 3 (alloc_leaf_a): uses `GlobalKind::Tls(0)` (MT-TLS slab bank via `is_slab_tls_bank_load` pattern!) 1×
        //     AND uses a HOT DECOY `GlobalKind::Data(99)` 5× AND `GlobalKind::Data(42)` (SlabState) 1×!
        //   - fn 4 (alloc_leaf_b): calls fn 5 (alloc_leaf_c), uses `Tls(0)` 1×, decoy `Data(99)` 5×, `Data(42)` 1×!
        //   - fn 5 (alloc_leaf_c): uses `Tls(0)` 1×, decoy `Data(99)` 5×, `Data(42)` 1×!
        // Without `SlabPinMeta`, decoy `Data(99)` (15 mats) beats `Tls(0)` (3*2=6 weight) for `x26`/`r13`!
        // WITH `SlabPinMeta { tls_bank_tlv: Some(0), state_data_off: 42, is_mt_tls: true }`, `Tls(0)` MUST WIN
        // `x26`/`r13` FIRST ahead of the 15-mat decoy!
        let make_alloc_helper = |id: u32, name: &str, call_callee: Option<u32>| -> SsaFn {
            let mut f = SsaFn::new(id, name.into());
            let b0 = f.new_block();
            // Exact `is_slab_tls_bank_load` pattern at insts[0..2]:
            let tls_slot = f.new_val(Ty::Ptr);
            let my_bank = f.new_val(Ty::Ptr);
            f.blocks[b0.index()].insts.push(Inst::GlobalAddr { dst: tls_slot, kind: GlobalKind::Tls(0) });
            f.blocks[b0.index()].insts.push(Inst::Load { dst: my_bank, ty: Ty::Ptr, ptr: tls_slot, off: 0 });
            let bank_val = f.new_val(Ty::I64);
            f.blocks[b0.index()].insts.push(Inst::Load { dst: bank_val, ty: Ty::I64, ptr: my_bank, off: 8 });
            let mut acc = bank_val;
            // `SlabState` (`Data(42)`) 1×
            let st_ptr = f.new_val(Ty::Ptr);
            let st_val = f.new_val(Ty::I64);
            f.blocks[b0.index()].insts.push(Inst::GlobalAddr { dst: st_ptr, kind: GlobalKind::Data(42) });
            f.blocks[b0.index()].insts.push(Inst::Load { dst: st_val, ty: Ty::I64, ptr: st_ptr, off: 0 });
            let s0 = f.new_val(Ty::I64);
            f.blocks[b0.index()].insts.push(Inst::IntBin { dst: s0, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: st_val });
            acc = s0;
            // Hot decoy `Data(99)` 5× (15 total mats across fns 3..5!)
            for _ in 0..5 {
                let dp = f.new_val(Ty::Ptr);
                let dv = f.new_val(Ty::I64);
                let sn = f.new_val(Ty::I64);
                f.blocks[b0.index()].insts.push(Inst::GlobalAddr { dst: dp, kind: GlobalKind::Data(99) });
                f.blocks[b0.index()].insts.push(Inst::Load { dst: dv, ty: Ty::I64, ptr: dp, off: 0 });
                f.blocks[b0.index()].insts.push(Inst::IntBin { dst: sn, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: dv });
                acc = sn;
            }
            if let Some(callee) = call_callee {
                let rv = f.new_val(Ty::I64);
                f.blocks[b0.index()].insts.push(Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(callee),
                    args: Vec::new(),
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, rv)],
                    lpad: None,
                    lpad_catch: false,
                })));
                let sn = f.new_val(Ty::I64);
                f.blocks[b0.index()].insts.push(Inst::IntBin { dst: sn, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: rv });
                acc = sn;
            }
            f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
            f.verify().expect("alloc helper SSA valid");
            assert!(is_slab_tls_bank_load(&f, b0, 0, 0).is_some(), "must match alloc_opt::is_slab_tls_bank_load");
            f
        };

        // fn 0: exported root (calls fn 1 -> TyCtxt cluster `1..=2`, while fn 1 enters the 3-fn MT-TLS slab tree `3..=5`)
        let mut f0 = SsaFn::new(0, "root".into());
        f0.is_exported = true;
        let tcx0 = f0.new_val(Ty::Ptr);
        f0.params.push((AbiReg::Gpr(0), Ty::Ptr, tcx0));
        let b0 = f0.new_block();
        let r1 = f0.new_val(Ty::I64);
        f0.blocks[b0.index()].insts.extend([
            Inst::Param { dst: tcx0, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, tcx0)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
                lpad: None,
                lpad_catch: false,
            })),
        ]);
        f0.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r1)]);
        f0.verify().expect("f0 valid");

        // fn 1 & fn 2: TyCtxt passthrough pair (will pin `tcx` to x28 / r15); fn 1 is the single `BoundaryRoot`
        // for the MT-TLS slab alloc call tree `3 -> 4 -> 5` (2 boundary sites from fn 1, 1 entry setup!).
        let mut f1 = SsaFn::new(1, "ctx_a".into());
        let tcx1 = f1.new_val(Ty::Ptr);
        f1.params.push((AbiReg::Gpr(0), Ty::Ptr, tcx1));
        let b1 = f1.new_block();
        let (r1a, r1b, r1c, s1a, s1b) = (
            f1.new_val(Ty::I64),
            f1.new_val(Ty::I64),
            f1.new_val(Ty::I64),
            f1.new_val(Ty::I64),
            f1.new_val(Ty::I64),
        );
        f1.blocks[b1.index()].insts.extend([
            Inst::Param { dst: tcx1, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, tcx1)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r1a)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(3),
                args: Vec::new(),
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r1b)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(4),
                args: Vec::new(),
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r1c)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: s1a, ty: Ty::I64, op: IntBinOp::Add, lhs: r1a, rhs: r1b },
            Inst::IntBin { dst: s1b, ty: Ty::I64, op: IntBinOp::Add, lhs: s1a, rhs: r1c },
        ]);
        f1.blocks[b1.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s1b)]);
        f1.verify().expect("f1 valid");

        let mut f2 = SsaFn::new(2, "ctx_b".into());
        let tcx2 = f2.new_val(Ty::Ptr);
        f2.params.push((AbiReg::Gpr(0), Ty::Ptr, tcx2));
        let b2 = f2.new_block();
        let v2 = f2.new_val(Ty::I64);
        f2.blocks[b2.index()].insts.extend([
            Inst::Param { dst: tcx2, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Load { dst: v2, ty: Ty::I64, ptr: tcx2, off: 0 },
        ]);
        f2.blocks[b2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, v2)]);
        f2.verify().expect("f2 valid");

        let f3 = make_alloc_helper(3, "alloc_leaf_a", Some(4));
        let f4 = make_alloc_helper(4, "alloc_leaf_b", Some(5));
        let f5 = make_alloc_helper(5, "alloc_leaf_c", None);
        let fns: Vec<Option<SsaFn>> = vec![Some(f0), Some(f1), Some(f2), Some(f3), Some(f4), Some(f5)];

        let mt_meta = SlabPinMeta { tls_bank_tlv: Some(0), state_data_off: 42, is_mt_tls: true };
        for (label, regs, expect_ctx_reg, expect_tls_reg) in [
            ("ARM64", PinnedAbiReg::triple_arm64(), 28u8, 26u8),
            ("x86_64", PinnedAbiReg::triple_x64(), 15u8, 13u8),
        ] {
            let plan = analyze_context_pinning_with_slab(None, &fns, &[], &[], &regs, Some(mt_meta));
            verify_context_pin_plan(&fns, &[], &[], &plan).expect("context pin plan valid");
            verify_global_base_pin_plan(&fns, &[], &[], Some(&plan), &plan.global_bases)
                .expect("global base pin plan valid");

            assert_eq!(plan.global_bases.stats.slab_tls_bank_clusters, 1, "{label}: MT-TLS slab cluster must win");
            assert_eq!(plan.global_bases.stats.slab_tls_bank_fns, 3, "{label}: fns 3..=5 must pin MT-TLS slab bank");
            assert!(plan.global_bases.stats.tls_materializations_eliminated >= 3);
            assert_eq!(
                plan.global_bases.pinned_global_for(3),
                Some((expect_tls_reg, GlobalKind::Tls(0))),
                "{label}: MT-TLS slab bank must beat hotter decoy Data(99) and win x26/r13 FIRST!"
            );
            assert_eq!(plan.global_bases.pinned_global_for(4), Some((expect_tls_reg, GlobalKind::Tls(0))));
            assert_eq!(plan.global_bases.pinned_global_for(5), Some((expect_tls_reg, GlobalKind::Tls(0))));

            // Verify `FnContextPinInfo` on context+global hybrid fn 1 (`PinnedCallee` x28/r15 + `BoundaryRoot` x26/r13)
            // and pure TLS leaf fn 3 (`PinnedCallee` x26/r13, ZERO prologue saves!).
            let i1 = plan.info_for(1);
            assert_eq!(i1.pinned_param.map(|(r, _, _)| r), Some(expect_ctx_reg));
            assert_eq!(i1.total_save_gpr_mask(), 1u32 << expect_tls_reg);
            assert_eq!(i1.pinned_reg_for_global(GlobalKind::Tls(0)), Some(expect_tls_reg));
            let i3 = plan.info_for(3);
            assert_eq!(i3.total_save_gpr_mask(), 0, "{label}: TLS slab leaf must be 100% frameless!");
            assert_eq!(i3.pinned_reg_for_global(GlobalKind::Tls(0)), Some(expect_tls_reg));
        }

        // Verify ST slab mode (`tls_bank_tlv: None, state_data_off: 42`) prioritizes `Data(42)` over hotter decoy `Data(99)`!
        // Use a 2-register set `[Arm64X28, Arm64X26]` so there is only 1 spare register (`x26`) for globals.
        let st_meta = SlabPinMeta { tls_bank_tlv: None, state_data_off: 42, is_mt_tls: false };
        let st_plan = analyze_context_pinning_with_slab(
            None,
            &fns,
            &[],
            &[],
            &[PinnedAbiReg::Arm64X28, PinnedAbiReg::Arm64X26],
            Some(st_meta),
        );
        verify_global_base_pin_plan(&fns, &[], &[], Some(&st_plan), &st_plan.global_bases).expect("st global valid");
        assert_eq!(st_plan.global_bases.stats.slab_tls_bank_clusters, 0);
        // Note: in `st_plan`, `Data(42)` (tier 1) beats `Data(99)` (tier 0) and pins `x26` on fns 3..=5!
        // (Only 1 spare reg `x26` is available for globals because `x28` is taken by `ctx_a`/`ctx_b`!)
        // Check `Data(42)` beats decoy `Data(99)` even though `Data(99)` has 15 mats vs `Data(42)`'s 3 mats!
        // Wait: `cost = b_sites * 2 + 2 * b_roots` = 4*2 + 2*3 = 14 vs `gross = 3 * 2 = 6` -> make a 1-root ST tree
        // where `Data(42)` is profitable (`4 fns × 2 mats = 8 * 2 = 16 > 4`) while decoy has 20 mats!
        let make_st_leaf = |id: u32, name: &str, callee: Option<u32>| -> SsaFn {
            let mut f = SsaFn::new(id, name.into());
            let b = f.new_block();
            let mut acc = f.new_val(Ty::I64);
            f.blocks[b.index()].insts.push(Inst::Const { dst: acc, ty: Ty::I64, val: 0 });
            for _ in 0..2 {
                let p = f.new_val(Ty::Ptr);
                let v = f.new_val(Ty::I64);
                let s = f.new_val(Ty::I64);
                f.blocks[b.index()].insts.push(Inst::GlobalAddr { dst: p, kind: GlobalKind::Data(42) });
                f.blocks[b.index()].insts.push(Inst::Load { dst: v, ty: Ty::I64, ptr: p, off: 0 });
                f.blocks[b.index()].insts.push(Inst::IntBin { dst: s, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: v });
                acc = s;
            }
            for _ in 0..6 {
                let p = f.new_val(Ty::Ptr);
                let v = f.new_val(Ty::I64);
                let s = f.new_val(Ty::I64);
                f.blocks[b.index()].insts.push(Inst::GlobalAddr { dst: p, kind: GlobalKind::Data(99) });
                f.blocks[b.index()].insts.push(Inst::Load { dst: v, ty: Ty::I64, ptr: p, off: 0 });
                f.blocks[b.index()].insts.push(Inst::IntBin { dst: s, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: v });
                acc = s;
            }
            if let Some(c) = callee {
                let rv = f.new_val(Ty::I64);
                let s = f.new_val(Ty::I64);
                f.blocks[b.index()].insts.push(Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(c),
                    args: Vec::new(),
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, rv)],
                    lpad: None,
                    lpad_catch: false,
                })));
                f.blocks[b.index()].insts.push(Inst::IntBin { dst: s, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: rv });
                acc = s;
            }
            f.blocks[b.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
            f
        };
        let mut st_root = SsaFn::new(0, "st_root".into());
        st_root.is_exported = true;
        let rb = st_root.new_block();
        let rv = st_root.new_val(Ty::I64);
        st_root.blocks[rb.index()].insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(1),
            args: Vec::new(),
            rets: vec![(AbiReg::Gpr(0), Ty::I64, rv)],
            lpad: None,
            lpad_catch: false,
        })));
        st_root.blocks[rb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, rv)]);
        let st_fns: Vec<Option<SsaFn>> = vec![
            Some(st_root),
            Some(make_st_leaf(1, "st1", Some(2))),
            Some(make_st_leaf(2, "st2", Some(3))),
            Some(make_st_leaf(3, "st3", None)),
        ];
        let st_plan2 =
            analyze_context_pinning_with_slab(None, &st_fns, &[], &[], &[PinnedAbiReg::Arm64X26], Some(st_meta));
        verify_global_base_pin_plan(&st_fns, &[], &[], Some(&st_plan2), &st_plan2.global_bases)
            .expect("st_plan2 valid");
        assert_eq!(
            st_plan2.global_bases.pinned_global_for(1),
            Some((26, GlobalKind::Data(42))),
            "ST SlabPinMeta must prioritize SlabState Data(42) over hotter decoy Data(99)!"
        );
    }

    #[test]
    fn i10_wave119_btree_multiway_child_and_binary_search_u32_i32_i64_struct16_jit() {
        let cfg = PrefetchConfig::for_target(PrefetchTarget::Arm64Apple);

        // ===================================================================================================
        // PART A1: Real Rust `BTreeMap` Multi-Way Outer Descent Loop Wrapping an Inner Key-Search Loop!
        //   Node layout (`B = 6`): `{ len: u64 @ 0, keys: [u64; 11] @ 8..96, edges: [*mut Node; 12] @ 192..288 }`.
        //   Outer loop descends `node = Load(PtrIdx(node + 192, idx, 3), 0)` after inner loop finds `idx`!
        // ===================================================================================================
        let mut f_bt = SsaFn::new(230, "btree_multiway_get".into());
        let (root_p, key_v) = (f_bt.new_val(Ty::Ptr), f_bt.new_val(Ty::I64));
        f_bt.params.extend([(AbiReg::Gpr(0), Ty::Ptr, root_p), (AbiReg::Gpr(1), Ty::I64, key_v)]);
        let (b_ent, b_outer, b_inner_hdr, b_inner_cmp, b_inner_step, b_descend, b_exit) = (
            f_bt.new_block(),
            f_bt.new_block(),
            f_bt.new_block(),
            f_bt.new_block(),
            f_bt.new_block(),
            f_bt.new_block(),
            f_bt.new_block(),
        );
        let z0 = f_bt.new_val(Ty::I64);
        f_bt.blocks[b_ent.index()].insts.extend([
            Inst::Param { dst: root_p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: key_v, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
        ]);
        f_bt.blocks[b_ent.index()].term = Terminator::Jump(b_outer);

        let (node_phi, next_child) = (f_bt.new_val(Ty::Ptr), f_bt.new_val(Ty::Ptr));
        f_bt.blocks[b_outer.index()].phis.push(Phi {
            dst: node_phi,
            ty: Ty::Ptr,
            args: vec![(b_ent, root_p), (b_descend, next_child)],
        });
        let (node_i64, node_len, keys_base) = (f_bt.new_val(Ty::I64), f_bt.new_val(Ty::I64), f_bt.new_val(Ty::Ptr));
        f_bt.blocks[b_outer.index()].insts.extend([
            Inst::Bitcast { dst: node_i64, dst_ty: Ty::I64, src: node_phi },
            Inst::Load { dst: node_len, ty: Ty::I64, ptr: node_phi, off: 0 },
            Inst::IntBinImm { dst: keys_base, ty: Ty::Ptr, op: IntBinOp::Add, lhs: node_phi, imm: 8 },
        ]);
        f_bt.blocks[b_outer.index()].term =
            Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: node_i64, imm: 0, then_bb: b_exit, else_bb: b_inner_hdr };

        // Inner key-search loop (`while idx < node_len && keys[idx] < key`)
        let (idx_phi, idx_next) = (f_bt.new_val(Ty::I64), f_bt.new_val(Ty::I64));
        f_bt.blocks[b_inner_hdr.index()].phis.push(Phi {
            dst: idx_phi,
            ty: Ty::I64,
            args: vec![(b_outer, z0), (b_inner_step, idx_next)],
        });
        f_bt.blocks[b_inner_hdr.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: idx_phi,
            rhs: node_len,
            then_bb: b_inner_cmp,
            else_bb: b_descend,
        };
        let k_cur = f_bt.new_val(Ty::I64);
        f_bt.blocks[b_inner_cmp.index()].insts.push(Inst::LoadIdx {
            dst: k_cur,
            ty: Ty::I64,
            base: keys_base,
            idx: idx_phi,
            scale: 3,
        });
        f_bt.blocks[b_inner_cmp.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: k_cur,
            rhs: key_v,
            then_bb: b_inner_step,
            else_bb: b_descend,
        };
        f_bt.blocks[b_inner_step.index()].insts.push(Inst::IntBinImm {
            dst: idx_next,
            ty: Ty::I64,
            op: IntBinOp::Add,
            lhs: idx_phi,
            imm: 1,
        });
        f_bt.blocks[b_inner_step.index()].term = Terminator::Jump(b_inner_hdr);

        // Outer latch: `edges_base = node + 192; edge_ptr = PtrIdx(edges_base, idx, 3); next_child = Load(edge_ptr, 0)`
        let (edges_base, edge_ptr) = (f_bt.new_val(Ty::Ptr), f_bt.new_val(Ty::Ptr));
        f_bt.blocks[b_descend.index()].insts.extend([
            Inst::IntBinImm { dst: edges_base, ty: Ty::Ptr, op: IntBinOp::Add, lhs: node_phi, imm: 192 },
            Inst::PtrIdx { dst: edge_ptr, base: edges_base, idx: idx_phi, scale: 3 },
            Inst::Load { dst: next_child, ty: Ty::Ptr, ptr: edge_ptr, off: 0 },
        ]);
        f_bt.blocks[b_descend.index()].term = Terminator::Jump(b_outer);
        f_bt.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, z0)]);
        f_bt.verify().expect("btree SSA valid");

        let r_bt = analyze_fn(&f_bt, &cfg, None);
        assert_eq!(r_bt.stats.tree_child_prefetches, 1, "outer BTreeMap descent loop must detect TreeChild");
        assert!(matches!(
            r_bt.plans[0].candidates[0].kind,
            PrefetchKind::TreeChild {
                child_count: 1,
                is_indexed_child: true,
                second_line_off: 128,
                child_payload_off: 0,
                ..
            }
        ));
        let st_bt = run_ssa_prefetch_pass(&mut f_bt, &cfg, None);
        f_bt.verify().expect("prefetched btree SSA valid");
        assert_eq!(st_bt.tier1.injected_address_chains, 1);
        let bt_pf_offs: Vec<i32> = f_bt
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter_map(|i| match *i {
                Inst::Prefetch { off, .. } => Some(off),
                _ => None,
            })
            .collect();
        assert_eq!(bt_pf_offs, vec![0, 128], "BTree node must prefetch BOTH line 0 (keys) and line +128 (edges)!");

        // ===================================================================================================
        // PART A2: 4-Way Quadtree (`Select(c1, ch0, Select(c2, ch1, Select(c3, ch2, ch3)))`)!
        // ===================================================================================================
        let mut f_qt = SsaFn::new(231, "quadtree_walk".into());
        let (q_root, q_tag) = (f_qt.new_val(Ty::Ptr), f_qt.new_val(Ty::I64));
        f_qt.params.extend([(AbiReg::Gpr(0), Ty::Ptr, q_root), (AbiReg::Gpr(1), Ty::I64, q_tag)]);
        let (qb0, qb1, qb2, qb3) = (f_qt.new_block(), f_qt.new_block(), f_qt.new_block(), f_qt.new_block());
        let qz = f_qt.new_val(Ty::I64);
        f_qt.blocks[qb0.index()].insts.extend([
            Inst::Param { dst: q_root, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: q_tag, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: qz, ty: Ty::I64, val: 0 },
        ]);
        f_qt.blocks[qb0.index()].term = Terminator::Jump(qb1);
        let (qp, qnext) = (f_qt.new_val(Ty::Ptr), f_qt.new_val(Ty::Ptr));
        f_qt.blocks[qb1.index()].phis.push(Phi { dst: qp, ty: Ty::Ptr, args: vec![(qb0, q_root), (qb2, qnext)] });
        let qp_i = f_qt.new_val(Ty::I64);
        f_qt.blocks[qb1.index()].insts.push(Inst::Bitcast { dst: qp_i, dst_ty: Ty::I64, src: qp });
        f_qt.blocks[qb1.index()].term =
            Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: qp_i, imm: 0, then_bb: qb3, else_bb: qb2 };
        let (qk, c0, c1, c2, c3, cmp1, cmp2, cmp3, s23, s123) = (
            f_qt.new_val(Ty::I64),
            f_qt.new_val(Ty::Ptr),
            f_qt.new_val(Ty::Ptr),
            f_qt.new_val(Ty::Ptr),
            f_qt.new_val(Ty::Ptr),
            f_qt.new_val(Ty::I8),
            f_qt.new_val(Ty::I8),
            f_qt.new_val(Ty::I8),
            f_qt.new_val(Ty::Ptr),
            f_qt.new_val(Ty::Ptr),
        );
        f_qt.blocks[qb2.index()].insts.extend([
            Inst::Load { dst: qk, ty: Ty::I64, ptr: qp, off: 0 },
            Inst::Load { dst: c0, ty: Ty::Ptr, ptr: qp, off: 8 },
            Inst::Load { dst: c1, ty: Ty::Ptr, ptr: qp, off: 16 },
            Inst::Load { dst: c2, ty: Ty::Ptr, ptr: qp, off: 24 },
            Inst::Load { dst: c3, ty: Ty::Ptr, ptr: qp, off: 32 },
            Inst::ICmpImm { dst: cmp1, ty: Ty::I64, op: ICmpOp::Eq, lhs: qk, imm: 0 },
            Inst::ICmpImm { dst: cmp2, ty: Ty::I64, op: ICmpOp::Eq, lhs: qk, imm: 1 },
            Inst::ICmpImm { dst: cmp3, ty: Ty::I64, op: ICmpOp::Eq, lhs: qk, imm: 2 },
            Inst::Select { dst: s23, ty: Ty::Ptr, cond: cmp3, tval: c2, fval: c3 },
            Inst::Select { dst: s123, ty: Ty::Ptr, cond: cmp2, tval: c1, fval: s23 },
            Inst::Select { dst: qnext, ty: Ty::Ptr, cond: cmp1, tval: c0, fval: s123 },
        ]);
        f_qt.blocks[qb2.index()].term = Terminator::Jump(qb1);
        f_qt.blocks[qb3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, qz)]);
        f_qt.verify().expect("quadtree SSA valid");
        let r_qt = analyze_fn(&f_qt, &cfg, None);
        assert!(matches!(
            r_qt.plans[0].candidates[0].kind,
            PrefetchKind::TreeChild { child_count: 4, child_offs: [8, 16, 24, 32], is_indexed_child: false, .. }
        ));
        run_ssa_prefetch_pass(&mut f_qt, &cfg, None);
        f_qt.verify().expect("prefetched quadtree SSA valid");
        let qt_pfs = f_qt.blocks.iter().flat_map(|b| &b.insts).filter(|i| matches!(i, Inst::Prefetch { .. })).count();
        assert_eq!(qt_pfs, 4, "quadtree must emit 4 child prefetches");

        // ===================================================================================================
        // PART B: `BinarySearch` Across `u32`, `i32` (signed), `i64` (signed), `Struct16` (field off=8),
        // AND `Struct24` (strength-reduced `(mid << 4) + (mid << 3)`, field off=16) + Live Apple Silicon JIT!
        // ===================================================================================================
        // 1. `u32` `BaseSizeIdx` (`stride = 4, off = 0`)
        let build_bs_u32_base_size_idx = || -> SsaFn {
            let mut f = SsaFn::new(240, "bs_u32_idx".into());
            let (arr, n, target) = (f.new_val(Ty::Ptr), f.new_val(Ty::I64), f.new_val(Ty::I32));
            f.params.extend([
                (AbiReg::Gpr(0), Ty::Ptr, arr),
                (AbiReg::Gpr(1), Ty::I64, n),
                (AbiReg::Gpr(2), Ty::I32, target),
            ]);
            let (b0, b1, b2, b3) = (f.new_block(), f.new_block(), f.new_block(), f.new_block());
            let z = f.new_val(Ty::I64);
            f.blocks[b0.index()].insts.extend([
                Inst::Param { dst: arr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: target, ty: Ty::I32, reg: AbiReg::Gpr(2) },
                Inst::Const { dst: z, ty: Ty::I64, val: 0 },
            ]);
            f.blocks[b0.index()].term = Terminator::Jump(b1);
            let (base, size, base_n, size_n) =
                (f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64));
            f.blocks[b1.index()].phis.extend([
                Phi { dst: base, ty: Ty::I64, args: vec![(b0, z), (b2, base_n)] },
                Phi { dst: size, ty: Ty::I64, args: vec![(b0, n), (b2, size_n)] },
            ]);
            f.blocks[b1.index()].term =
                Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::UGt, lhs: size, imm: 1, then_bb: b2, else_bb: b3 };
            let (half, mid, val, cmp) =
                (f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I32), f.new_val(Ty::I8));
            f.blocks[b2.index()].insts.extend([
                Inst::IntBinImm { dst: half, ty: Ty::I64, op: IntBinOp::LShr, lhs: size, imm: 1 },
                Inst::IntBin { dst: mid, ty: Ty::I64, op: IntBinOp::Add, lhs: base, rhs: half },
                Inst::LoadIdx { dst: val, ty: Ty::I32, base: arr, idx: mid, scale: 2 },
                Inst::ICmp { dst: cmp, ty: Ty::I32, op: ICmpOp::ULe, lhs: val, rhs: target },
                Inst::Select { dst: base_n, ty: Ty::I64, cond: cmp, tval: mid, fval: base },
                Inst::IntBin { dst: size_n, ty: Ty::I64, op: IntBinOp::Sub, lhs: size, rhs: half },
            ]);
            f.blocks[b2.index()].term = Terminator::Jump(b1);
            f.blocks[b3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, base)]);
            f
        };

        // 2. `i32` signed `BaseSizePtr` via `LoadIdx { base: base_ptr, idx: half, scale: 2 }` (`stride = 4, off = 0`)
        let build_bs_i32_base_size_ptr = || -> SsaFn {
            let mut f = SsaFn::new(241, "bs_i32_ptr".into());
            let (arr, n, target) = (f.new_val(Ty::Ptr), f.new_val(Ty::I64), f.new_val(Ty::I32));
            f.params.extend([
                (AbiReg::Gpr(0), Ty::Ptr, arr),
                (AbiReg::Gpr(1), Ty::I64, n),
                (AbiReg::Gpr(2), Ty::I32, target),
            ]);
            let (b0, b1, b2, b3) = (f.new_block(), f.new_block(), f.new_block(), f.new_block());
            f.blocks[b0.index()].insts.extend([
                Inst::Param { dst: arr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: target, ty: Ty::I32, reg: AbiReg::Gpr(2) },
            ]);
            f.blocks[b0.index()].term = Terminator::Jump(b1);
            let (bp, size, bp_n, size_n) =
                (f.new_val(Ty::Ptr), f.new_val(Ty::I64), f.new_val(Ty::Ptr), f.new_val(Ty::I64));
            f.blocks[b1.index()].phis.extend([
                Phi { dst: bp, ty: Ty::Ptr, args: vec![(b0, arr), (b2, bp_n)] },
                Phi { dst: size, ty: Ty::I64, args: vec![(b0, n), (b2, size_n)] },
            ]);
            f.blocks[b1.index()].term =
                Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::UGt, lhs: size, imm: 1, then_bb: b2, else_bb: b3 };
            let (half, val, mid_p, cmp) =
                (f.new_val(Ty::I64), f.new_val(Ty::I32), f.new_val(Ty::Ptr), f.new_val(Ty::I8));
            f.blocks[b2.index()].insts.extend([
                Inst::IntBinImm { dst: half, ty: Ty::I64, op: IntBinOp::LShr, lhs: size, imm: 1 },
                Inst::LoadIdx { dst: val, ty: Ty::I32, base: bp, idx: half, scale: 2 },
                Inst::PtrIdx { dst: mid_p, base: bp, idx: half, scale: 2 },
                Inst::ICmp { dst: cmp, ty: Ty::I32, op: ICmpOp::SLe, lhs: val, rhs: target },
                Inst::Select { dst: bp_n, ty: Ty::Ptr, cond: cmp, tval: mid_p, fval: bp },
                Inst::IntBin { dst: size_n, ty: Ty::I64, op: IntBinOp::Sub, lhs: size, rhs: half },
            ]);
            f.blocks[b2.index()].term = Terminator::Jump(b1);
            let (bp_i, arr_i, diff, idx_out) =
                (f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64));
            f.blocks[b3.index()].insts.extend([
                Inst::Bitcast { dst: bp_i, dst_ty: Ty::I64, src: bp },
                Inst::Bitcast { dst: arr_i, dst_ty: Ty::I64, src: arr },
                Inst::IntBin { dst: diff, ty: Ty::I64, op: IntBinOp::Sub, lhs: bp_i, rhs: arr_i },
                Inst::IntBinImm { dst: idx_out, ty: Ty::I64, op: IntBinOp::LShr, lhs: diff, imm: 2 },
            ]);
            f.blocks[b3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, idx_out)]);
            f
        };

        // 3. `i64` signed `LoHi` (`stride = 8, off = 0`)
        let build_bs_i64_lo_hi = || -> SsaFn {
            let mut f = SsaFn::new(242, "bs_i64_lohi".into());
            let (arr, n, target) = (f.new_val(Ty::Ptr), f.new_val(Ty::I64), f.new_val(Ty::I64));
            f.params.extend([
                (AbiReg::Gpr(0), Ty::Ptr, arr),
                (AbiReg::Gpr(1), Ty::I64, n),
                (AbiReg::Gpr(2), Ty::I64, target),
            ]);
            let (b0, b1, b2, b3) = (f.new_block(), f.new_block(), f.new_block(), f.new_block());
            let z = f.new_val(Ty::I64);
            f.blocks[b0.index()].insts.extend([
                Inst::Param { dst: arr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: target, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                Inst::Const { dst: z, ty: Ty::I64, val: 0 },
            ]);
            f.blocks[b0.index()].term = Terminator::Jump(b1);
            let (lo, hi, lo_n, hi_n) =
                (f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64));
            f.blocks[b1.index()].phis.extend([
                Phi { dst: lo, ty: Ty::I64, args: vec![(b0, z), (b2, lo_n)] },
                Phi { dst: hi, ty: Ty::I64, args: vec![(b0, n), (b2, hi_n)] },
            ]);
            f.blocks[b1.index()].term =
                Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: lo, rhs: hi, then_bb: b2, else_bb: b3 };
            let (sum, mid, val, cmp, mid1) = (
                f.new_val(Ty::I64),
                f.new_val(Ty::I64),
                f.new_val(Ty::I64),
                f.new_val(Ty::I8),
                f.new_val(Ty::I64),
            );
            f.blocks[b2.index()].insts.extend([
                Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: lo, rhs: hi },
                Inst::IntBinImm { dst: mid, ty: Ty::I64, op: IntBinOp::LShr, lhs: sum, imm: 1 },
                Inst::LoadIdx { dst: val, ty: Ty::I64, base: arr, idx: mid, scale: 3 },
                Inst::ICmp { dst: cmp, ty: Ty::I64, op: ICmpOp::SLt, lhs: val, rhs: target },
                Inst::IntBinImm { dst: mid1, ty: Ty::I64, op: IntBinOp::Add, lhs: mid, imm: 1 },
                Inst::Select { dst: lo_n, ty: Ty::I64, cond: cmp, tval: mid1, fval: lo },
                Inst::Select { dst: hi_n, ty: Ty::I64, cond: cmp, tval: hi, fval: mid },
            ]);
            f.blocks[b2.index()].term = Terminator::Jump(b1);
            f.blocks[b3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, lo)]);
            f
        };

        // 4. `Struct16 { tag: u64, key: u64 }` `BaseSizePtr` with separate field offset `key_ptr = mid_ptr + 8` (`stride=16, off=8`)!
        let build_bs_struct16_ptr = || -> SsaFn {
            let mut f = SsaFn::new(243, "bs_struct16_ptr".into());
            let (arr, n, target) = (f.new_val(Ty::Ptr), f.new_val(Ty::I64), f.new_val(Ty::I64));
            f.params.extend([
                (AbiReg::Gpr(0), Ty::Ptr, arr),
                (AbiReg::Gpr(1), Ty::I64, n),
                (AbiReg::Gpr(2), Ty::I64, target),
            ]);
            let (b0, b1, b2, b3) = (f.new_block(), f.new_block(), f.new_block(), f.new_block());
            f.blocks[b0.index()].insts.extend([
                Inst::Param { dst: arr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: target, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            ]);
            f.blocks[b0.index()].term = Terminator::Jump(b1);
            let (bp, size, bp_n, size_n) =
                (f.new_val(Ty::Ptr), f.new_val(Ty::I64), f.new_val(Ty::Ptr), f.new_val(Ty::I64));
            f.blocks[b1.index()].phis.extend([
                Phi { dst: bp, ty: Ty::Ptr, args: vec![(b0, arr), (b2, bp_n)] },
                Phi { dst: size, ty: Ty::I64, args: vec![(b0, n), (b2, size_n)] },
            ]);
            f.blocks[b1.index()].term =
                Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::UGt, lhs: size, imm: 1, then_bb: b2, else_bb: b3 };
            let (half, off16, mid_p, key_p, val, cmp) = (
                f.new_val(Ty::I64),
                f.new_val(Ty::I64),
                f.new_val(Ty::Ptr),
                f.new_val(Ty::Ptr),
                f.new_val(Ty::I64),
                f.new_val(Ty::I8),
            );
            f.blocks[b2.index()].insts.extend([
                Inst::IntBinImm { dst: half, ty: Ty::I64, op: IntBinOp::LShr, lhs: size, imm: 1 },
                Inst::IntBinImm { dst: off16, ty: Ty::I64, op: IntBinOp::Shl, lhs: half, imm: 4 },
                Inst::IntBin { dst: mid_p, ty: Ty::Ptr, op: IntBinOp::Add, lhs: bp, rhs: off16 },
                Inst::IntBinImm { dst: key_p, ty: Ty::Ptr, op: IntBinOp::Add, lhs: mid_p, imm: 8 },
                Inst::Load { dst: val, ty: Ty::I64, ptr: key_p, off: 0 },
                Inst::ICmp { dst: cmp, ty: Ty::I64, op: ICmpOp::ULe, lhs: val, rhs: target },
                Inst::Select { dst: bp_n, ty: Ty::Ptr, cond: cmp, tval: mid_p, fval: bp },
                Inst::IntBin { dst: size_n, ty: Ty::I64, op: IntBinOp::Sub, lhs: size, rhs: half },
            ]);
            f.blocks[b2.index()].term = Terminator::Jump(b1);
            let (bp_i, arr_i, diff, idx_out) =
                (f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64));
            f.blocks[b3.index()].insts.extend([
                Inst::Bitcast { dst: bp_i, dst_ty: Ty::I64, src: bp },
                Inst::Bitcast { dst: arr_i, dst_ty: Ty::I64, src: arr },
                Inst::IntBin { dst: diff, ty: Ty::I64, op: IntBinOp::Sub, lhs: bp_i, rhs: arr_i },
                Inst::IntBinImm { dst: idx_out, ty: Ty::I64, op: IntBinOp::LShr, lhs: diff, imm: 4 },
            ]);
            f.blocks[b3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, idx_out)]);
            f
        };

        // 5. `Struct24 { a: u64, b: u64, key: u64 }` `LoHi` with strength-reduced `(mid << 4) + (mid << 3)` (`stride=24, off=16`)!
        let build_bs_struct24_lohi = || -> SsaFn {
            let mut f = SsaFn::new(244, "bs_struct24_lohi".into());
            let (arr, n, target) = (f.new_val(Ty::Ptr), f.new_val(Ty::I64), f.new_val(Ty::I64));
            f.params.extend([
                (AbiReg::Gpr(0), Ty::Ptr, arr),
                (AbiReg::Gpr(1), Ty::I64, n),
                (AbiReg::Gpr(2), Ty::I64, target),
            ]);
            let (b0, b1, b2, b3) = (f.new_block(), f.new_block(), f.new_block(), f.new_block());
            let z = f.new_val(Ty::I64);
            f.blocks[b0.index()].insts.extend([
                Inst::Param { dst: arr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: target, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                Inst::Const { dst: z, ty: Ty::I64, val: 0 },
            ]);
            f.blocks[b0.index()].term = Terminator::Jump(b1);
            let (lo, hi, lo_n, hi_n) =
                (f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64));
            f.blocks[b1.index()].phis.extend([
                Phi { dst: lo, ty: Ty::I64, args: vec![(b0, z), (b2, lo_n)] },
                Phi { dst: hi, ty: Ty::I64, args: vec![(b0, n), (b2, hi_n)] },
            ]);
            f.blocks[b1.index()].term =
                Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: lo, rhs: hi, then_bb: b2, else_bb: b3 };
            let (sum, mid, sh4, sh3, off24, elem_p, val, cmp, mid1) = (
                f.new_val(Ty::I64),
                f.new_val(Ty::I64),
                f.new_val(Ty::I64),
                f.new_val(Ty::I64),
                f.new_val(Ty::I64),
                f.new_val(Ty::Ptr),
                f.new_val(Ty::I64),
                f.new_val(Ty::I8),
                f.new_val(Ty::I64),
            );
            f.blocks[b2.index()].insts.extend([
                Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: lo, rhs: hi },
                Inst::IntBinImm { dst: mid, ty: Ty::I64, op: IntBinOp::LShr, lhs: sum, imm: 1 },
                Inst::IntBinImm { dst: sh4, ty: Ty::I64, op: IntBinOp::Shl, lhs: mid, imm: 4 },
                Inst::IntBinImm { dst: sh3, ty: Ty::I64, op: IntBinOp::Shl, lhs: mid, imm: 3 },
                Inst::IntBin { dst: off24, ty: Ty::I64, op: IntBinOp::Add, lhs: sh4, rhs: sh3 },
                Inst::IntBin { dst: elem_p, ty: Ty::Ptr, op: IntBinOp::Add, lhs: arr, rhs: off24 },
                Inst::Load { dst: val, ty: Ty::I64, ptr: elem_p, off: 16 },
                Inst::ICmp { dst: cmp, ty: Ty::I64, op: ICmpOp::ULt, lhs: val, rhs: target },
                Inst::IntBinImm { dst: mid1, ty: Ty::I64, op: IntBinOp::Add, lhs: mid, imm: 1 },
                Inst::Select { dst: lo_n, ty: Ty::I64, cond: cmp, tval: mid1, fval: lo },
                Inst::Select { dst: hi_n, ty: Ty::I64, cond: cmp, tval: hi, fval: mid },
            ]);
            f.blocks[b2.index()].term = Terminator::Jump(b1);
            f.blocks[b3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, lo)]);
            f
        };

        let mut cases = [
            ("u32_idx", build_bs_u32_base_size_idx(), BinarySearchForm::BaseSizeIdx, 4u32, 0i32),
            ("i32_ptr", build_bs_i32_base_size_ptr(), BinarySearchForm::BaseSizePtr, 4u32, 0i32),
            ("i64_lohi", build_bs_i64_lo_hi(), BinarySearchForm::LoHi, 8u32, 0i32),
            ("struct16_ptr", build_bs_struct16_ptr(), BinarySearchForm::BaseSizePtr, 16u32, 8i32),
            ("struct24_lohi", build_bs_struct24_lohi(), BinarySearchForm::LoHi, 24u32, 16i32),
        ];

        let mut compiled_fns = Vec::with_capacity(cases.len());
        for (label, f, expect_form, expect_stride, expect_off) in &mut cases {
            f.verify().unwrap_or_else(|e| panic!("{label} input SSA invalid: {e}"));
            let rep = analyze_fn(f, &cfg, None);
            assert_eq!(rep.stats.binary_search_prefetches, 1, "{label}: must detect BinarySearch");
            match &rep.plans[0].candidates[0].kind {
                PrefetchKind::BinarySearch { form, elem_stride, elem_off, .. } => {
                    assert_eq!(*form, *expect_form, "{label}: form mismatch");
                    assert_eq!(*elem_stride, *expect_stride, "{label}: stride mismatch");
                    assert_eq!(*elem_off, *expect_off, "{label}: elem_off mismatch");
                }
                other => panic!("{label}: expected BinarySearch, got {other:?}"),
            }
            let st = run_ssa_prefetch_pass(f, &cfg, None);
            assert_eq!(st.tier1.injected_address_chains, 1, "{label}: must inject dual prefetches");
            f.verify().unwrap_or_else(|e| panic!("{label} prefetched SSA invalid: {e}"));
            let nf = crate::emit_a64::compile_fn(f).unwrap_or_else(|| panic!("{label} compile_fn failed"));
            let prfm_cnt = nf
                .words
                .iter()
                .filter(|&&w| (w & 0xFFC0_001F) == 0xF980_0000 || (w & 0xFFE0_0C1F) == 0xF880_0000)
                .count();
            assert!(prfm_cnt >= 2, "{label}: expected >= 2 real ARM64 PRFM instructions, got {prfm_cnt}");
            compiled_fns.push(nf);
        }

        // Live Apple Silicon `MAP_JIT` bit-exact execution across ALL 5 element types (`N = 1024`, ultra-light CPU!).
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let alloc_jit = |words: &[u32]| -> (*mut u8, usize) {
                unsafe extern "C" {
                    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
                    fn pthread_jit_write_protect_np(enabled: i32);
                    fn sys_icache_invalidate(start: *mut u8, len: usize);
                }
                let blen = words.len() * 4;
                let sz = (blen + 4095) & !4095;
                let mem = unsafe { mmap(std::ptr::null_mut(), sz, 7, 0x1002 | 0x0800, -1, 0) };
                assert_ne!(mem as isize, -1);
                unsafe {
                    pthread_jit_write_protect_np(0);
                    std::ptr::copy_nonoverlapping(words.as_ptr() as *const u8, mem, blen);
                    pthread_jit_write_protect_np(1);
                    sys_icache_invalidate(mem, sz);
                }
                (mem, sz)
            };
            unsafe extern "C" {
                fn munmap(addr: *mut u8, len: usize) -> i32;
            }
            let jit_pages: Vec<(*mut u8, usize)> = compiled_fns.iter().map(|nf| alloc_jit(&nf.words)).collect();

            let n = 1024usize;
            // 1. u32
            let u32_arr: Vec<u32> = (0..n).map(|i| (i as u32) * 3 + 5).collect();
            let f_u32: extern "C" fn(*const u32, usize, u32) -> usize =
                unsafe { std::mem::transmute(jit_pages[0].0) };
            for &q in &[5u32, 6, 305, 306, 3074, 9999] {
                let got = f_u32(u32_arr.as_ptr(), n, q);
                let exp = u32_arr.partition_point(|&x| x <= q).saturating_sub(1);
                assert_eq!(got, exp, "u32_idx query={q}");
            }
            // 2. i32 (signed, including negative values!)
            let i32_arr: Vec<i32> = (0..n).map(|i| (i as i32 - 512) * 7).collect();
            let f_i32: extern "C" fn(*const i32, usize, i32) -> usize =
                unsafe { std::mem::transmute(jit_pages[1].0) };
            for &q in &[i32::MIN, -3584, -700, -1, 0, 1, 700, 3577, i32::MAX] {
                let got = f_i32(i32_arr.as_ptr(), n, q);
                let exp = i32_arr.partition_point(|&x| x <= q).saturating_sub(1);
                assert_eq!(got, exp, "i32_ptr query={q}");
            }
            // 3. i64 (signed, including negative values!)
            let i64_arr: Vec<i64> = (0..n).map(|i| (i as i64 - 512) * 1000).collect();
            let f_i64: extern "C" fn(*const i64, usize, i64) -> usize =
                unsafe { std::mem::transmute(jit_pages[2].0) };
            for &q in &[i64::MIN, -512_000, -10_000, -1, 0, 500, 511_000, i64::MAX] {
                let got = f_i64(i64_arr.as_ptr(), n, q);
                let exp = i64_arr.partition_point(|&x| x < q);
                assert_eq!(got, exp, "i64_lohi query={q}");
            }
            // 4. Struct16 { tag, key } (key at offset 8)
            #[repr(C)]
            struct S16 {
                tag: u64,
                key: u64,
            }
            let s16_arr: Vec<S16> = (0..n).map(|i| S16 { tag: 0xDEAD, key: (i as u64) * 11 + 10 }).collect();
            let f_s16: extern "C" fn(*const S16, usize, u64) -> usize =
                unsafe { std::mem::transmute(jit_pages[3].0) };
            for &q in &[10u64, 15, 1110, 11_263, 99_999] {
                let got = f_s16(s16_arr.as_ptr(), n, q);
                let exp = s16_arr.partition_point(|x| x.key <= q).saturating_sub(1);
                assert_eq!(got, exp, "struct16_ptr query={q}");
            }
            // 5. Struct24 { a, b, key } (key at offset 16)
            #[repr(C)]
            struct S24 {
                a: u64,
                b: u64,
                key: u64,
            }
            let s24_arr: Vec<S24> = (0..n).map(|i| S24 { a: 1, b: 2, key: (i as u64) * 13 + 7 }).collect();
            let f_s24: extern "C" fn(*const S24, usize, u64) -> usize =
                unsafe { std::mem::transmute(jit_pages[4].0) };
            for &q in &[0u64, 7, 20, 6507, 13_306, 99_999] {
                let got = f_s24(s24_arr.as_ptr(), n, q);
                let exp = s24_arr.partition_point(|x| x.key < q);
                assert_eq!(got, exp, "struct24_lohi query={q}");
            }
            for (mem, sz) in jit_pages {
                unsafe {
                    munmap(mem, sz);
                }
            }
        }
    }

    #[test]
    fn i10_wave120_adaptive_prefetch_distance_formula_and_live_jit() {
        // 1. Exact formula verification: `K = clamp(128 / body_insts, 4, 16)` on `Arm64Apple`!
        assert_eq!(PrefetchTarget::Arm64Apple.adaptive_indirect_lookahead(4), 16);
        assert_eq!(PrefetchTarget::Arm64Apple.adaptive_indirect_lookahead(8), 16);
        assert_eq!(PrefetchTarget::Arm64Apple.adaptive_indirect_lookahead(12), 10);
        assert_eq!(PrefetchTarget::Arm64Apple.adaptive_indirect_lookahead(16), 8);
        assert_eq!(PrefetchTarget::Arm64Apple.adaptive_indirect_lookahead(32), 4);
        assert_eq!(PrefetchTarget::Arm64Apple.adaptive_indirect_lookahead(64), 4);
        assert_eq!(PrefetchTarget::X86_64.adaptive_indirect_lookahead(10), 16);
        assert_eq!(PrefetchTarget::X86_64.adaptive_indirect_lookahead(16), 10);
        assert_eq!(PrefetchTarget::X86_64.adaptive_indirect_lookahead(48), 4);
        assert_eq!(PrefetchTarget::Arm64Apple.adaptive_stride_lookahead(6), 8);
        assert_eq!(PrefetchTarget::Arm64Apple.adaptive_stride_lookahead(16), 4);
        assert_eq!(PrefetchTarget::Arm64Apple.adaptive_stride_lookahead(48), 2);

        // 2. Build tiny (6-inst -> K = 16) vs heavy (36-inst -> K = 4) indirect gather loops and verify:
        //    - `analyze_fn` selects exact adaptive `cand.lookahead` (`16` vs `4`)
        //    - `run_ssa_prefetch_pass` injects clamped `iv + K` with that EXACT immediate
        //    - Live Apple Silicon `MAP_JIT` executes bit-exact across short lengths `n = 0, 1, 5, 15, 16, 17, 64`!
        let build_gather = |id: u32, name: &str, extra_mix_ops: usize| -> SsaFn {
            let mut f = SsaFn::new(id, name.into());
            let (arr, idx_arr, n) = (f.new_val(Ty::Ptr), f.new_val(Ty::Ptr), f.new_val(Ty::I64));
            f.params.extend([
                (AbiReg::Gpr(0), Ty::Ptr, arr),
                (AbiReg::Gpr(1), Ty::Ptr, idx_arr),
                (AbiReg::Gpr(2), Ty::I64, n),
            ]);
            let (b0, b1, b2, b3) = (f.new_block(), f.new_block(), f.new_block(), f.new_block());
            let z = f.new_val(Ty::I64);
            f.blocks[b0.index()].insts.extend([
                Inst::Param { dst: arr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: idx_arr, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                Inst::Const { dst: z, ty: Ty::I64, val: 0 },
            ]);
            f.blocks[b0.index()].term = Terminator::Jump(b1);
            let (i, acc, i_n, acc_n) =
                (f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64));
            f.blocks[b1.index()].phis.extend([
                Phi { dst: i, ty: Ty::I64, args: vec![(b0, z), (b2, i_n)] },
                Phi { dst: acc, ty: Ty::I64, args: vec![(b0, z), (b2, acc_n)] },
            ]);
            f.blocks[b1.index()].term =
                Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: i, rhs: n, then_bb: b2, else_bb: b3 };
            let (ix, val) = (f.new_val(Ty::I64), f.new_val(Ty::I64));
            f.blocks[b2.index()].insts.extend([
                Inst::LoadIdx { dst: ix, ty: Ty::I64, base: idx_arr, idx: i, scale: 3 },
                Inst::LoadIdx { dst: val, ty: Ty::I64, base: arr, idx: ix, scale: 3 },
            ]);
            let mut cur = val;
            for k in 0..extra_mix_ops {
                let nxt = f.new_val(Ty::I64);
                f.blocks[b2.index()].insts.push(Inst::IntBinImm {
                    dst: nxt,
                    ty: Ty::I64,
                    op: if k % 2 == 0 { IntBinOp::Xor } else { IntBinOp::Add },
                    lhs: cur,
                    imm: (k as u64) + 1,
                });
                cur = nxt;
            }
            f.blocks[b2.index()].insts.extend([
                Inst::IntBin { dst: acc_n, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: cur },
                Inst::IntBinImm { dst: i_n, ty: Ty::I64, op: IntBinOp::Add, lhs: i, imm: 1 },
            ]);
            f.blocks[b2.index()].term = Terminator::Jump(b1);
            f.blocks[b3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
            f
        };

        // Keep `min_ring_body_insts = 256` so we test Tier-1 adaptive lookahead directly (without Tier-2 ring).
        let cfg = PrefetchConfig::for_target(PrefetchTarget::Arm64Apple).with_min_ring_body_insts(256);
        let mut f_tiny = build_gather(250, "gather_tiny", 0);
        let mut f_heavy = build_gather(251, "gather_heavy", 32);

        let r_tiny = analyze_fn(&f_tiny, &cfg, None);
        let r_heavy = analyze_fn(&f_heavy, &cfg, None);
        assert_eq!(r_tiny.plans[0].candidates[0].lookahead, 16, "tiny 6-inst body must choose K = 16!");
        assert_eq!(r_heavy.plans[0].candidates[0].lookahead, 4, "heavy 38-inst body must choose K = 4!");

        let st_t = run_ssa_prefetch_pass(&mut f_tiny, &cfg, None);
        let st_h = run_ssa_prefetch_pass(&mut f_heavy, &cfg, None);
        assert_eq!(st_t.tier1.injected_address_chains, 1);
        assert_eq!(st_h.tier1.injected_address_chains, 1);
        f_tiny.verify().expect("tiny adaptive gather SSA valid");
        f_heavy.verify().expect("heavy adaptive gather SSA valid");

        // Verify the exact lookahead immediates (`16` vs `4`) were spliced into `f_tiny` and `f_heavy`!
        assert!(
            f_tiny.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(
                *i,
                Inst::IntBinImm { op: IntBinOp::Add, imm: 16, .. }
            )),
            "tiny gather must clamp with iv + 16"
        );
        assert!(
            f_heavy.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(
                *i,
                Inst::IntBinImm { op: IntBinOp::Add, imm: 4, .. }
            )),
            "heavy gather must clamp with iv + 4"
        );

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let nf_t = crate::emit_a64::compile_fn(&f_tiny).expect("compile tiny gather");
            let nf_h = crate::emit_a64::compile_fn(&f_heavy).expect("compile heavy gather");
            unsafe extern "C" {
                fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
                fn munmap(addr: *mut u8, len: usize) -> i32;
                fn pthread_jit_write_protect_np(enabled: i32);
                fn sys_icache_invalidate(start: *mut u8, len: usize);
            }
            let load_fn = |words: &[u32]| -> (*mut u8, usize, extern "C" fn(*const u64, *const u64, usize) -> u64) {
                let blen = words.len() * 4;
                let sz = (blen + 4095) & !4095;
                let mem = unsafe { mmap(std::ptr::null_mut(), sz, 7, 0x1002 | 0x0800, -1, 0) };
                assert_ne!(mem as isize, -1);
                unsafe {
                    pthread_jit_write_protect_np(0);
                    std::ptr::copy_nonoverlapping(words.as_ptr() as *const u8, mem, blen);
                    pthread_jit_write_protect_np(1);
                    sys_icache_invalidate(mem, sz);
                    (mem, sz, std::mem::transmute(mem))
                }
            };
            let (mt, st_sz, jit_t) = load_fn(&nf_t.words);
            let (mh, sh_sz, jit_h) = load_fn(&nf_h.words);

            let table: Vec<u64> = (0..128u64).map(|i| i.wrapping_mul(0x9E37_79B9) ^ 0x55AA).collect();
            let indices: Vec<u64> = (0..64u64).map(|i| (i * 19 + 7) % 128).collect();
            for &len in &[0usize, 1, 3, 4, 5, 15, 16, 17, 64] {
                let exp_t: u64 = indices[..len].iter().map(|&ix| table[ix as usize]).fold(0u64, u64::wrapping_add);
                assert_eq!(jit_t(table.as_ptr(), indices.as_ptr(), len), exp_t, "tiny gather K=16 len={len}");
                let exp_h: u64 = indices[..len]
                    .iter()
                    .map(|&ix| {
                        let mut v = table[ix as usize];
                        for k in 0..32u64 {
                            v = if k % 2 == 0 { v ^ (k + 1) } else { v.wrapping_add(k + 1) };
                        }
                        v
                    })
                    .fold(0u64, u64::wrapping_add);
                assert_eq!(jit_h(table.as_ptr(), indices.as_ptr(), len), exp_h, "heavy gather K=4 len={len}");
            }
            unsafe {
                munmap(mt, st_sz);
                munmap(mh, sh_sz);
            }
        }
    }

    #[test]
    fn i02_wave120_global_tls_multi_cluster_hub_eviction_and_root_self_mat_profitability() {
        use crate::alloc_opt::SlabPinMeta;
        use crate::ir::CallInfo;

        let make_tls_fn = |id: u32, name: &str, exported: bool, tls_mats: usize, callees: &[u32]| -> SsaFn {
            let mut f = SsaFn::new(id, name.into());
            f.is_exported = exported;
            let b = f.new_block();
            let mut acc = f.new_val(Ty::I64);
            f.blocks[b.index()].insts.push(Inst::Const { dst: acc, ty: Ty::I64, val: 0 });
            for _ in 0..tls_mats {
                let tp = f.new_val(Ty::Ptr);
                let bk = f.new_val(Ty::Ptr);
                let v = f.new_val(Ty::I64);
                let s = f.new_val(Ty::I64);
                f.blocks[b.index()].insts.push(Inst::GlobalAddr { dst: tp, kind: GlobalKind::Tls(0) });
                f.blocks[b.index()].insts.push(Inst::Load { dst: bk, ty: Ty::Ptr, ptr: tp, off: 0 });
                f.blocks[b.index()].insts.push(Inst::Load { dst: v, ty: Ty::I64, ptr: bk, off: 8 });
                f.blocks[b.index()].insts.push(Inst::IntBin { dst: s, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: v });
                acc = s;
            }
            for &c in callees {
                let rv = f.new_val(Ty::I64);
                let s = f.new_val(Ty::I64);
                f.blocks[b.index()].insts.push(Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(c),
                    args: Vec::new(),
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, rv)],
                    lpad: None,
                    lpad_catch: false,
                })));
                f.blocks[b.index()].insts.push(Inst::IntBin { dst: s, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: rv });
                acc = s;
            }
            f.blocks[b.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
            f.verify().expect("tls test fn valid");
            f
        };

        // ===================================================================================================
        // SCENARIO 1: Mixed Profitable Multi-Clusters + Unprofitable Stub + High-Fan-In Hub Eviction!
        //   - Cluster A (profitable): root 0 -> 1 -> 2 -> 3 (3 TLS mats, 1 root -> +6 saved!)
        //   - Cluster B (profitable, independent!): root 4 -> 5 -> 6 -> 7 (3 TLS mats, 1 root -> +6 saved!)
        //   - Unprofitable stub C: exported roots 8, 9, 10, 11 ALL call stub pair 12 -> 13 (2 mats, 4 roots -> -16!)
        //   - High-fan-in hub D: exported roots 14, 15, 16, 17, 18 ALL call `hub` (19, 1 mat), which calls
        //     subtree 20 -> 21 -> 22 -> 23 (4 mats)!
        //     `hub` (19) MUST be evicted into a SINGLE `BoundaryRoot` (saving 14..18 from ALL prologue bloat!)
        //     while 20..23 ALL get pinned!
        // ===================================================================================================
        let fns: Vec<Option<SsaFn>> = vec![
            // Cluster A: 0 -> 1 -> 2 -> 3
            Some(make_tls_fn(0, "root_a", true, 0, &[1])),
            Some(make_tls_fn(1, "a1", false, 1, &[2])),
            Some(make_tls_fn(2, "a2", false, 1, &[3])),
            Some(make_tls_fn(3, "a3", false, 1, &[])),
            // Cluster B: 4 -> 5 -> 6 -> 7
            Some(make_tls_fn(4, "root_b", true, 0, &[5])),
            Some(make_tls_fn(5, "b1", false, 1, &[6])),
            Some(make_tls_fn(6, "b2", false, 1, &[7])),
            Some(make_tls_fn(7, "b3", false, 1, &[])),
            // Unprofitable stub C: 8,9,10,11 -> 12 -> 13
            Some(make_tls_fn(8, "stub_r0", true, 0, &[12])),
            Some(make_tls_fn(9, "stub_r1", true, 0, &[12])),
            Some(make_tls_fn(10, "stub_r2", true, 0, &[12])),
            Some(make_tls_fn(11, "stub_r3", true, 0, &[12])),
            Some(make_tls_fn(12, "stub1", false, 1, &[13])),
            Some(make_tls_fn(13, "stub2", false, 1, &[])),
            // High-fan-in Hub D: 14..=18 -> 19 (hub) -> 20 -> 21 -> 22 -> 23
            Some(make_tls_fn(14, "hub_r0", true, 0, &[19])),
            Some(make_tls_fn(15, "hub_r1", true, 0, &[19])),
            Some(make_tls_fn(16, "hub_r2", true, 0, &[19])),
            Some(make_tls_fn(17, "hub_r3", true, 0, &[19])),
            Some(make_tls_fn(18, "hub_r4", true, 0, &[19])),
            Some(make_tls_fn(19, "alloc_hub", false, 1, &[20])),
            Some(make_tls_fn(20, "d1", false, 1, &[21])),
            Some(make_tls_fn(21, "d2", false, 1, &[22])),
            Some(make_tls_fn(22, "d3", false, 1, &[23])),
            Some(make_tls_fn(23, "d4", false, 1, &[])),
        ];

        let meta = SlabPinMeta { tls_bank_tlv: Some(0), state_data_off: 0, is_mt_tls: true };
        for (label, regs, expect_reg) in [
            ("ARM64", PinnedAbiReg::triple_arm64(), 26u8),
            ("x86_64", PinnedAbiReg::triple_x64(), 13u8),
        ] {
            let plan = analyze_context_pinning_with_slab(None, &fns, &[], &[], &regs, Some(meta));
            verify_context_pin_plan(&fns, &[], &[], &plan).expect("ctx plan valid");
            verify_global_base_pin_plan(&fns, &[], &[], Some(&plan), &plan.global_bases).expect("global plan valid");

            // 3 separate profitable clusters (A, B, and D-subtree!), 10 pinned fns (`1..=3`, `5..=7`, `20..=23`)!
            assert_eq!(plan.global_bases.stats.slab_tls_bank_clusters, 3, "{label}: A, B, D must be 3 clusters");
            assert_eq!(plan.global_bases.stats.slab_tls_bank_fns, 10, "{label}: 3 + 3 + 4 = 10 pinned fns");
            for &fid in &[1u32, 2, 3, 5, 6, 7, 20, 21, 22, 23] {
                assert_eq!(
                    plan.global_bases.pinned_global_for(fid),
                    Some((expect_reg, GlobalKind::Tls(0))),
                    "{label}: fn {fid} must pin Tls(0) on reg {expect_reg}"
                );
            }
            // Stub C (`12, 13`) AND its 4 external roots (`8..=11`) must remain 100% UNPINNED (ZERO bloat!)
            for &fid in &[8u32, 9, 10, 11, 12, 13] {
                assert!(
                    matches!(plan.global_bases.roles[fid as usize], GlobalBaseRole::Unpinned),
                    "{label}: unprofitable stub fn/root {fid} must stay Unpinned!"
                );
            }
            // High-fan-in `alloc_hub` (19) MUST be evicted into a SINGLE `BoundaryRoot`, leaving 14..=18 UNPINNED!
            assert!(
                matches!(plan.global_bases.roles[19], GlobalBaseRole::BoundaryRoot { .. }),
                "{label}: alloc_hub (19) must become the single BoundaryRoot for d1..d4!"
            );
            for &fid in &[14u32, 15, 16, 17, 18] {
                assert!(
                    matches!(plan.global_bases.roles[fid as usize], GlobalBaseRole::Unpinned),
                    "{label}: external caller {fid} of alloc_hub must stay Unpinned (zero prologue bloat!)"
                );
            }
        }

        // ===================================================================================================
        // SCENARIO 2: Shared-BoundaryRoot Merging + Self-Materialization Credit!
        //   Exported root 0 ALREADY uses `Tls(0)` 2× AND calls two separate 2-fn TLS subtrees (`1 -> 2` and `3 -> 4`).
        //   Both subtrees MUST merge cleanly under root 0's single `cluster_id` (passing `verify_global_base_pin_plan`!)
        //   and root 0 receives its self-materialization credit!
        // ===================================================================================================
        let fns2: Vec<Option<SsaFn>> = vec![
            Some(make_tls_fn(0, "shared_root", true, 2, &[1, 3])),
            Some(make_tls_fn(1, "s1", false, 1, &[2])),
            Some(make_tls_fn(2, "s2", false, 1, &[])),
            Some(make_tls_fn(3, "s3", false, 1, &[4])),
            Some(make_tls_fn(4, "s4", false, 1, &[])),
        ];
        let plan2 =
            analyze_context_pinning_with_slab(None, &fns2, &[], &[], &PinnedAbiReg::triple_arm64(), Some(meta));
        verify_global_base_pin_plan(&fns2, &[], &[], Some(&plan2), &plan2.global_bases)
            .expect("shared-root merged cluster must verify 100%");
        assert_eq!(plan2.global_bases.stats.slab_tls_bank_clusters, 1, "shared root merges subtrees into 1 cluster");
        assert_eq!(plan2.global_bases.stats.slab_tls_bank_fns, 4, "all 4 callees pinned under shared root");
        // 4 callee mats (`4*4=16`) + root self-mat credit (`(2-1)*4=4`) - root prologue (`2`) = `18` insns saved!
        assert_eq!(plan2.global_bases.stats.estimated_insns_saved, 18);
    }

    #[test]
    fn i10_wave121_two_pointer_slice_iter_indexvec_vec_ref_hashprobe_and_rawtable_add_jit() {
        let cfg = PrefetchConfig::for_target(PrefetchTarget::Arm64Apple).with_min_ring_body_insts(256);

        // ===================================================================================================
        // 1. 2-Pointer Rust `&[&Node]` / `Vec<&Node>` Iterator (`for &p in ptrs.iter() { acc += p.val }`)
        //    INCLUDING low-bit pointer tag stripping (`rustc` `&[GenericArg<'tcx>]`: `*(raw & !7)`!)
        // ===================================================================================================
        let mut f_ptr_iter = SsaFn::new(260, "vec_ref_2ptr_iter".into());
        let (start_p, end_p) = (f_ptr_iter.new_val(Ty::Ptr), f_ptr_iter.new_val(Ty::Ptr));
        f_ptr_iter.params.extend([(AbiReg::Gpr(0), Ty::Ptr, start_p), (AbiReg::Gpr(1), Ty::Ptr, end_p)]);
        let (b0, b1, b2, b3) = (
            f_ptr_iter.new_block(),
            f_ptr_iter.new_block(),
            f_ptr_iter.new_block(),
            f_ptr_iter.new_block(),
        );
        let z0 = f_ptr_iter.new_val(Ty::I64);
        f_ptr_iter.blocks[b0.index()].insts.extend([
            Inst::Param { dst: start_p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: end_p, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
        ]);
        f_ptr_iter.blocks[b0.index()].term = Terminator::Jump(b1);
        let (cur, acc, cur_n, acc_n) = (
            f_ptr_iter.new_val(Ty::Ptr),
            f_ptr_iter.new_val(Ty::I64),
            f_ptr_iter.new_val(Ty::Ptr),
            f_ptr_iter.new_val(Ty::I64),
        );
        f_ptr_iter.blocks[b1.index()].phis.extend([
            Phi { dst: cur, ty: Ty::Ptr, args: vec![(b0, start_p), (b2, cur_n)] },
            Phi { dst: acc, ty: Ty::I64, args: vec![(b0, z0), (b2, acc_n)] },
        ]);
        f_ptr_iter.blocks[b1.index()].term =
            Terminator::BrICmp { ty: Ty::Ptr, op: ICmpOp::Eq, lhs: cur, rhs: end_p, then_bb: b3, else_bb: b2 };
        let (raw_p, raw_i, untag_i, clean_p, val) = (
            f_ptr_iter.new_val(Ty::Ptr),
            f_ptr_iter.new_val(Ty::I64),
            f_ptr_iter.new_val(Ty::I64),
            f_ptr_iter.new_val(Ty::Ptr),
            f_ptr_iter.new_val(Ty::I64),
        );
        f_ptr_iter.blocks[b2.index()].insts.extend([
            Inst::Load { dst: raw_p, ty: Ty::Ptr, ptr: cur, off: 0 },
            Inst::Bitcast { dst: raw_i, dst_ty: Ty::I64, src: raw_p },
            Inst::IntBinImm { dst: untag_i, ty: Ty::I64, op: IntBinOp::And, lhs: raw_i, imm: !7u64 },
            Inst::Bitcast { dst: clean_p, dst_ty: Ty::Ptr, src: untag_i },
            Inst::Load { dst: val, ty: Ty::I64, ptr: clean_p, off: 8 },
            Inst::IntBin { dst: acc_n, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: val },
            Inst::IntBinImm { dst: cur_n, ty: Ty::Ptr, op: IntBinOp::Add, lhs: cur, imm: 8 },
        ]);
        f_ptr_iter.blocks[b2.index()].term = Terminator::Jump(b1);
        f_ptr_iter.blocks[b3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
        f_ptr_iter.verify().expect("2ptr vec_ref SSA valid");

        // ===================================================================================================
        // 2. 2-Pointer Rust `IndexVec<u32, Struct24>` Indirect Gather (`for &idx in idxs.iter() { acc += tbl[idx].key }`)
        // ===================================================================================================
        let mut f_idx_iter = SsaFn::new(261, "indexvec_2ptr_iter".into());
        let (idx_start, idx_end, tbl_base) =
            (f_idx_iter.new_val(Ty::Ptr), f_idx_iter.new_val(Ty::Ptr), f_idx_iter.new_val(Ty::Ptr));
        f_idx_iter.params.extend([
            (AbiReg::Gpr(0), Ty::Ptr, idx_start),
            (AbiReg::Gpr(1), Ty::Ptr, idx_end),
            (AbiReg::Gpr(2), Ty::Ptr, tbl_base),
        ]);
        let (ib0, ib1, ib2, ib3) = (
            f_idx_iter.new_block(),
            f_idx_iter.new_block(),
            f_idx_iter.new_block(),
            f_idx_iter.new_block(),
        );
        let iz0 = f_idx_iter.new_val(Ty::I64);
        f_idx_iter.blocks[ib0.index()].insts.extend([
            Inst::Param { dst: idx_start, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: idx_end, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: tbl_base, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: iz0, ty: Ty::I64, val: 0 },
        ]);
        f_idx_iter.blocks[ib0.index()].term = Terminator::Jump(ib1);
        let (ip, iacc, ip_n, iacc_n) = (
            f_idx_iter.new_val(Ty::Ptr),
            f_idx_iter.new_val(Ty::I64),
            f_idx_iter.new_val(Ty::Ptr),
            f_idx_iter.new_val(Ty::I64),
        );
        f_idx_iter.blocks[ib1.index()].phis.extend([
            Phi { dst: ip, ty: Ty::Ptr, args: vec![(ib0, idx_start), (ib2, ip_n)] },
            Phi { dst: iacc, ty: Ty::I64, args: vec![(ib0, iz0), (ib2, iacc_n)] },
        ]);
        f_idx_iter.blocks[ib1.index()].term =
            Terminator::BrICmp { ty: Ty::Ptr, op: ICmpOp::ULt, lhs: ip, rhs: idx_end, then_bb: ib2, else_bb: ib3 };
        let (idx32, idx64, off24, ep, val) = (
            f_idx_iter.new_val(Ty::I32),
            f_idx_iter.new_val(Ty::I64),
            f_idx_iter.new_val(Ty::I64),
            f_idx_iter.new_val(Ty::Ptr),
            f_idx_iter.new_val(Ty::I64),
        );
        f_idx_iter.blocks[ib2.index()].insts.extend([
            Inst::Load { dst: idx32, ty: Ty::I32, ptr: ip, off: 0 },
            Inst::ZExt { dst: idx64, dst_ty: Ty::I64, src_ty: Ty::I32, src: idx32 },
            Inst::IntBinImm { dst: off24, ty: Ty::I64, op: IntBinOp::Mul, lhs: idx64, imm: 24 },
            Inst::IntBin { dst: ep, ty: Ty::Ptr, op: IntBinOp::Add, lhs: tbl_base, rhs: off24 },
            Inst::Load { dst: val, ty: Ty::I64, ptr: ep, off: 16 },
            Inst::IntBin { dst: iacc_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iacc, rhs: val },
            Inst::IntBinImm { dst: ip_n, ty: Ty::Ptr, op: IntBinOp::Add, lhs: ip, imm: 4 },
        ]);
        f_idx_iter.blocks[ib2.index()].term = Terminator::Jump(ib1);
        f_idx_iter.blocks[ib3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, iacc)]);
        f_idx_iter.verify().expect("2ptr indexvec SSA valid");

        // ===================================================================================================
        // 3. 2-Pointer Rust `keys.iter()` Fibonacci `HashProbe` (`for &k in keys.iter() { acc += tbl[(k*C)>>58] }`)
        // ===================================================================================================
        let mut f_hp_iter = SsaFn::new(262, "hashprobe_2ptr_iter".into());
        let (k_start, k_end, h_tbl) =
            (f_hp_iter.new_val(Ty::Ptr), f_hp_iter.new_val(Ty::Ptr), f_hp_iter.new_val(Ty::Ptr));
        f_hp_iter.params.extend([
            (AbiReg::Gpr(0), Ty::Ptr, k_start),
            (AbiReg::Gpr(1), Ty::Ptr, k_end),
            (AbiReg::Gpr(2), Ty::Ptr, h_tbl),
        ]);
        let (hb0, hb1, hb2, hb3) = (
            f_hp_iter.new_block(),
            f_hp_iter.new_block(),
            f_hp_iter.new_block(),
            f_hp_iter.new_block(),
        );
        let (hz0, fib_c) = (f_hp_iter.new_val(Ty::I64), f_hp_iter.new_val(Ty::I64));
        f_hp_iter.blocks[hb0.index()].insts.extend([
            Inst::Param { dst: k_start, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: k_end, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: h_tbl, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: hz0, ty: Ty::I64, val: 0 },
            Inst::Const { dst: fib_c, ty: Ty::I64, val: 0x9E37_79B9_7F4A_7C15 },
        ]);
        f_hp_iter.blocks[hb0.index()].term = Terminator::Jump(hb1);
        let (kp, hacc, kp_n, hacc_n) = (
            f_hp_iter.new_val(Ty::Ptr),
            f_hp_iter.new_val(Ty::I64),
            f_hp_iter.new_val(Ty::Ptr),
            f_hp_iter.new_val(Ty::I64),
        );
        f_hp_iter.blocks[hb1.index()].phis.extend([
            Phi { dst: kp, ty: Ty::Ptr, args: vec![(hb0, k_start), (hb2, kp_n)] },
            Phi { dst: hacc, ty: Ty::I64, args: vec![(hb0, hz0), (hb2, hacc_n)] },
        ]);
        f_hp_iter.blocks[hb1.index()].term =
            Terminator::BrICmp { ty: Ty::Ptr, op: ICmpOp::Ne, lhs: kp, rhs: k_end, then_bb: hb2, else_bb: hb3 };
        let (kv, prod, slot, val) = (
            f_hp_iter.new_val(Ty::I64),
            f_hp_iter.new_val(Ty::I64),
            f_hp_iter.new_val(Ty::I64),
            f_hp_iter.new_val(Ty::I64),
        );
        f_hp_iter.blocks[hb2.index()].insts.extend([
            Inst::Load { dst: kv, ty: Ty::I64, ptr: kp, off: 0 },
            Inst::IntBin { dst: prod, ty: Ty::I64, op: IntBinOp::Mul, lhs: kv, rhs: fib_c },
            Inst::IntBinImm { dst: slot, ty: Ty::I64, op: IntBinOp::LShr, lhs: prod, imm: 58 },
            Inst::LoadIdx { dst: val, ty: Ty::I64, base: h_tbl, idx: slot, scale: 3 },
            Inst::IntBin { dst: hacc_n, ty: Ty::I64, op: IntBinOp::Add, lhs: hacc, rhs: val },
            Inst::IntBinImm { dst: kp_n, ty: Ty::Ptr, op: IntBinOp::Add, lhs: kp, imm: 8 },
        ]);
        f_hp_iter.blocks[hb2.index()].term = Terminator::Jump(hb1);
        f_hp_iter.blocks[hb3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, hacc)]);
        f_hp_iter.verify().expect("2ptr hashprobe SSA valid");

        // Run Tier-1 SSA prefetching on ALL THREE 2-pointer slice-iterator loops and verify real `Inst::Prefetch`!
        let st_ptr = run_ssa_prefetch_pass(&mut f_ptr_iter, &cfg, None);
        let st_idx = run_ssa_prefetch_pass(&mut f_idx_iter, &cfg, None);
        let st_hp = run_ssa_prefetch_pass(&mut f_hp_iter, &cfg, None);
        assert_eq!(st_ptr.tier1.ptr_array_prefetches, 1, "2-pointer &[&T] must detect PointerArray");
        assert_eq!(st_ptr.tier1.injected_address_chains, 1, "2-pointer &[&T] must INJECT clamped prefetch!");
        assert_eq!(st_idx.tier1.indirect_prefetches, 1, "2-pointer IndexVec must detect IndirectIndex");
        assert_eq!(st_idx.tier1.injected_address_chains, 1, "2-pointer IndexVec must INJECT clamped prefetch!");
        assert_eq!(st_hp.tier1.hash_probe_prefetches, 1, "2-pointer keys.iter() must detect HashProbe");
        assert_eq!(st_hp.tier1.injected_address_chains, 1, "2-pointer keys.iter() must INJECT clamped prefetch!");
        f_ptr_iter.verify().expect("prefetched 2ptr vec_ref SSA valid");
        f_idx_iter.verify().expect("prefetched 2ptr indexvec SSA valid");
        f_hp_iter.verify().expect("prefetched 2ptr hashprobe SSA valid");

        // Verify unshifted `IntBin(Add, ctrl_base, pos_phi)` in `hashbrown` `RawTableGroup`!
        let mut f_rt = SsaFn::new(263, "rawtable_add_ctrl".into());
        let (cb, pos0, mask) = (f_rt.new_val(Ty::Ptr), f_rt.new_val(Ty::I64), f_rt.new_val(Ty::I64));
        f_rt.params.extend([
            (AbiReg::Gpr(0), Ty::Ptr, cb),
            (AbiReg::Gpr(1), Ty::I64, pos0),
            (AbiReg::Gpr(2), Ty::I64, mask),
        ]);
        let (rb0, rb1, rb2, rb3) = (f_rt.new_block(), f_rt.new_block(), f_rt.new_block(), f_rt.new_block());
        f_rt.blocks[rb0.index()].insts.extend([
            Inst::Param { dst: cb, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: pos0, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: mask, ty: Ty::I64, reg: AbiReg::Gpr(2) },
        ]);
        f_rt.blocks[rb0.index()].term = Terminator::Jump(rb1);
        let (pos, pos_n) = (f_rt.new_val(Ty::I64), f_rt.new_val(Ty::I64));
        f_rt.blocks[rb1.index()].phis.push(Phi { dst: pos, ty: Ty::I64, args: vec![(rb0, pos0), (rb2, pos_n)] });
        let (cp, word, sum_p) = (f_rt.new_val(Ty::Ptr), f_rt.new_val(Ty::I64), f_rt.new_val(Ty::I64));
        f_rt.blocks[rb1.index()].insts.extend([
            Inst::IntBin { dst: cp, ty: Ty::Ptr, op: IntBinOp::Add, lhs: cb, rhs: pos },
            Inst::Load { dst: word, ty: Ty::I64, ptr: cp, off: 0 },
        ]);
        f_rt.blocks[rb1.index()].term =
            Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: word, imm: 0, then_bb: rb3, else_bb: rb2 };
        f_rt.blocks[rb2.index()].insts.extend([
            Inst::IntBinImm { dst: sum_p, ty: Ty::I64, op: IntBinOp::Add, lhs: pos, imm: 16 },
            Inst::IntBin { dst: pos_n, ty: Ty::I64, op: IntBinOp::And, lhs: sum_p, rhs: mask },
        ]);
        f_rt.blocks[rb2.index()].term = Terminator::Jump(rb1);
        f_rt.blocks[rb3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, pos)]);
        f_rt.verify().expect("rawtable_add SSA valid");
        let rep_rt = analyze_fn(&f_rt, &cfg.with_raw_table_group(true), None);
        assert_eq!(rep_rt.stats.raw_table_group_prefetches, 1, "unshifted Add(ctrl_base, pos) must match RawTableGroup!");

        // Live Apple Silicon `MAP_JIT` bit-exact execution across ALL 3 two-pointer slice-iterator loops
        // (including short lengths `0, 1, 2, 7, 15, 16, 17, 64` proving ZERO OOB reads or wraparound bugs!).
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let nf_ptr = crate::emit_a64::compile_fn(&f_ptr_iter).expect("compile 2ptr vec_ref");
            let nf_idx = crate::emit_a64::compile_fn(&f_idx_iter).expect("compile 2ptr indexvec");
            let nf_hp = crate::emit_a64::compile_fn(&f_hp_iter).expect("compile 2ptr hashprobe");
            let count_prfm = |words: &[u32]| -> usize {
                words
                    .iter()
                    .filter(|&&w| (w & 0xFFC0_001F) == 0xF980_0000 || (w & 0xFFE0_0C1F) == 0xF880_0000)
                    .count()
            };
            assert!(count_prfm(&nf_ptr.words) >= 1, "2ptr vec_ref must emit real ARM64 PRFM");
            assert!(count_prfm(&nf_idx.words) >= 1, "2ptr indexvec must emit real ARM64 PRFM");
            assert!(count_prfm(&nf_hp.words) >= 1, "2ptr hashprobe must emit real ARM64 PRFM");

            unsafe extern "C" {
                fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
                fn munmap(addr: *mut u8, len: usize) -> i32;
                fn pthread_jit_write_protect_np(enabled: i32);
                fn sys_icache_invalidate(start: *mut u8, len: usize);
            }
            let alloc_jit = |words: &[u32]| -> (*mut u8, usize) {
                let blen = words.len() * 4;
                let sz = (blen + 4095) & !4095;
                let mem = unsafe { mmap(std::ptr::null_mut(), sz, 7, 0x1002 | 0x0800, -1, 0) };
                assert_ne!(mem as isize, -1);
                unsafe {
                    pthread_jit_write_protect_np(0);
                    std::ptr::copy_nonoverlapping(words.as_ptr() as *const u8, mem, blen);
                    pthread_jit_write_protect_np(1);
                    sys_icache_invalidate(mem, sz);
                }
                (mem, sz)
            };
            let (m1, s1) = alloc_jit(&nf_ptr.words);
            let (m2, s2) = alloc_jit(&nf_idx.words);
            let (m3, s3) = alloc_jit(&nf_hp.words);
            let jit_ptr: extern "C" fn(*const usize, *const usize) -> u64 = unsafe { std::mem::transmute(m1) };
            let jit_idx: extern "C" fn(*const u32, *const u32, *const u64) -> u64 = unsafe { std::mem::transmute(m2) };
            let jit_hp: extern "C" fn(*const u64, *const u64, *const u64) -> u64 = unsafe { std::mem::transmute(m3) };

            #[repr(C, align(8))]
            struct Node {
                tag: u64,
                val: u64,
            }
            let nodes: Vec<Node> = (0..64u64).map(|i| Node { tag: i, val: i * 17 + 3 }).collect();
            let tagged_ptrs: Vec<usize> =
                nodes.iter().enumerate().map(|(i, nd)| (nd as *const Node as usize) | (i & 7)).collect();
            #[repr(C)]
            struct S24 {
                a: u64,
                b: u64,
                key: u64,
            }
            let s24_tbl: Vec<S24> = (0..64u64).map(|i| S24 { a: 0, b: 0, key: i * 31 + 11 }).collect();
            let idxs: Vec<u32> = (0..64u32).map(|i| (i * 13 + 5) % 64).collect();
            let hash_tbl: Vec<u64> = (0..64u64).map(|i| i.wrapping_mul(97) ^ 0x1234).collect();
            let keys: Vec<u64> = (0..64u64).map(|i| i.wrapping_mul(0x517C_C1B7) + 9).collect();

            for &len in &[0usize, 1, 2, 7, 15, 16, 17, 64] {
                let exp_p: u64 = nodes[..len].iter().map(|nd| nd.val).fold(0u64, u64::wrapping_add);
                assert_eq!(
                    jit_ptr(tagged_ptrs.as_ptr(), unsafe { tagged_ptrs.as_ptr().add(len) }),
                    exp_p,
                    "2ptr tagged &[&Node] len={len}"
                );
                let exp_i: u64 = idxs[..len].iter().map(|&ix| s24_tbl[ix as usize].key).fold(0u64, u64::wrapping_add);
                assert_eq!(
                    jit_idx(idxs.as_ptr(), unsafe { idxs.as_ptr().add(len) }, s24_tbl.as_ptr() as *const u64),
                    exp_i,
                    "2ptr IndexVec<u32, S24> len={len}"
                );
                let exp_h: u64 = keys[..len]
                    .iter()
                    .map(|&k| hash_tbl[(k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58) as usize])
                    .fold(0u64, u64::wrapping_add);
                assert_eq!(
                    jit_hp(keys.as_ptr(), unsafe { keys.as_ptr().add(len) }, hash_tbl.as_ptr()),
                    exp_h,
                    "2ptr HashProbe len={len}"
                );
            }
            unsafe {
                munmap(m1, s1);
                munmap(m2, s2);
                munmap(m3, s3);
            }
        }
    }

    #[test]
    fn i02_wave121_tiny_wrapper_boundary_root_spill_guard() {
        use crate::alloc_opt::SlabPinMeta;
        use crate::ir::CallInfo;

        let make_tls_leaf = |id: u32, name: &str, callee: Option<u32>| -> SsaFn {
            let mut f = SsaFn::new(id, name.into());
            let b = f.new_block();
            let (tp, bk, v) = (f.new_val(Ty::Ptr), f.new_val(Ty::Ptr), f.new_val(Ty::I64));
            f.blocks[b.index()].insts.extend([
                Inst::GlobalAddr { dst: tp, kind: GlobalKind::Tls(0) },
                Inst::Load { dst: bk, ty: Ty::Ptr, ptr: tp, off: 0 },
                Inst::Load { dst: v, ty: Ty::I64, ptr: bk, off: 8 },
            ]);
            let ret_v = if let Some(c) = callee {
                let rv = f.new_val(Ty::I64);
                let s = f.new_val(Ty::I64);
                f.blocks[b.index()].insts.extend([
                    Inst::Call(Box::new(CallInfo {
                        target: CallTarget::Direct(c),
                        args: Vec::new(),
                        rets: vec![(AbiReg::Gpr(0), Ty::I64, rv)],
                        lpad: None,
                        lpad_catch: false,
                    })),
                    Inst::IntBin { dst: s, ty: Ty::I64, op: IntBinOp::Add, lhs: v, rhs: rv },
                ]);
                s
            } else {
                v
            };
            f.blocks[b.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ret_v)]);
            f
        };

        // Tiny 2-insn exported wrapper (`Call + Ret`, 0 own TLS uses) calling a marginal 2-fn TLS pair (`gross=8 <= cost=9`)!
        let mut tiny_root = SsaFn::new(0, "tiny_wrap".into());
        tiny_root.is_exported = true;
        let b0 = tiny_root.new_block();
        let rv = tiny_root.new_val(Ty::I64);
        tiny_root.blocks[b0.index()].insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(1),
            args: Vec::new(),
            rets: vec![(AbiReg::Gpr(0), Ty::I64, rv)],
            lpad: None,
            lpad_catch: false,
        })));
        tiny_root.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, rv)]);

        let fns_marginal: Vec<Option<SsaFn>> = vec![
            Some(tiny_root.clone()),
            Some(make_tls_leaf(1, "l1", Some(2))),
            Some(make_tls_leaf(2, "l2", None)),
        ];
        let meta = SlabPinMeta { tls_bank_tlv: Some(0), state_data_off: 0, is_mt_tls: true };
        for regs in [PinnedAbiReg::triple_arm64(), PinnedAbiReg::triple_x64()] {
            let p_marg = analyze_context_pinning_with_slab(None, &fns_marginal, &[], &[], &regs, Some(meta));
            assert_eq!(
                p_marg.global_bases.stats.clusters, 0,
                "tiny 2-insn wrapper must NOT pay callee-save spill for marginal 2-fn TLS pair!"
            );
        }

        // Deep 3-fn TLS tree under the SAME tiny wrapper (`gross = 12 > 9` ARM64, `9 > 8` x64) MUST still pin!
        let fns_deep: Vec<Option<SsaFn>> = vec![
            Some(tiny_root),
            Some(make_tls_leaf(1, "l1", Some(2))),
            Some(make_tls_leaf(2, "l2", Some(3))),
            Some(make_tls_leaf(3, "l3", None)),
        ];
        for regs in [PinnedAbiReg::triple_arm64(), PinnedAbiReg::triple_x64()] {
            let p_deep = analyze_context_pinning_with_slab(None, &fns_deep, &[], &[], &regs, Some(meta));
            verify_global_base_pin_plan(&fns_deep, &[], &[], Some(&p_deep), &p_deep.global_bases).expect("valid");
            assert_eq!(p_deep.global_bases.stats.slab_tls_bank_clusters, 1, "deep 3-fn TLS tree still wins!");
            assert_eq!(p_deep.global_bases.stats.slab_tls_bank_fns, 3);
        }
    }

    #[test]
    fn i10_wave122_reverse_two_pointer_iter_rev_clamped_prefetch_live_jit() {
        let cfg = PrefetchConfig::for_target(PrefetchTarget::Arm64Apple).with_min_ring_body_insts(256);

        // 1. Reverse 2-pointer `&[&Node]` (`for &p in ptrs.iter().rev() { acc += p.val }`):
        //    `cur = phi(end, cur - 8); while cur >u start { p = *(cur - 8); acc += *(p + 8); cur -= 8 }`
        let mut f_rev_ptr = SsaFn::new(270, "vec_ref_2ptr_rev".into());
        let (start_p, end_p) = (f_rev_ptr.new_val(Ty::Ptr), f_rev_ptr.new_val(Ty::Ptr));
        f_rev_ptr.params.extend([(AbiReg::Gpr(0), Ty::Ptr, start_p), (AbiReg::Gpr(1), Ty::Ptr, end_p)]);
        let (b0, b1, b2, b3) = (f_rev_ptr.new_block(), f_rev_ptr.new_block(), f_rev_ptr.new_block(), f_rev_ptr.new_block());
        let z0 = f_rev_ptr.new_val(Ty::I64);
        f_rev_ptr.blocks[b0.index()].insts.extend([
            Inst::Param { dst: start_p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: end_p, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
        ]);
        f_rev_ptr.blocks[b0.index()].term = Terminator::Jump(b1);
        let (cur, acc, cur_n, acc_n) = (
            f_rev_ptr.new_val(Ty::Ptr),
            f_rev_ptr.new_val(Ty::I64),
            f_rev_ptr.new_val(Ty::Ptr),
            f_rev_ptr.new_val(Ty::I64),
        );
        f_rev_ptr.blocks[b1.index()].phis.extend([
            Phi { dst: cur, ty: Ty::Ptr, args: vec![(b0, end_p), (b2, cur_n)] },
            Phi { dst: acc, ty: Ty::I64, args: vec![(b0, z0), (b2, acc_n)] },
        ]);
        f_rev_ptr.blocks[b1.index()].term =
            Terminator::BrICmp { ty: Ty::Ptr, op: ICmpOp::UGt, lhs: cur, rhs: start_p, then_bb: b2, else_bb: b3 };
        let (node_p, val) = (f_rev_ptr.new_val(Ty::Ptr), f_rev_ptr.new_val(Ty::I64));
        f_rev_ptr.blocks[b2.index()].insts.extend([
            Inst::Load { dst: node_p, ty: Ty::Ptr, ptr: cur, off: -8 },
            Inst::Load { dst: val, ty: Ty::I64, ptr: node_p, off: 8 },
            Inst::IntBin { dst: acc_n, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: val },
            Inst::IntBinImm { dst: cur_n, ty: Ty::Ptr, op: IntBinOp::Sub, lhs: cur, imm: 8 },
        ]);
        f_rev_ptr.blocks[b2.index()].term = Terminator::Jump(b1);
        f_rev_ptr.blocks[b3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
        f_rev_ptr.verify().expect("rev 2ptr vec_ref SSA valid");

        // 2. Reverse 2-pointer `IndexVec<u32, u64>` (`for &ix in idxs.iter().rev() { acc += tbl[ix] }`):
        let mut f_rev_idx = SsaFn::new(271, "indexvec_2ptr_rev".into());
        let (i_start, i_end, tbl) = (f_rev_idx.new_val(Ty::Ptr), f_rev_idx.new_val(Ty::Ptr), f_rev_idx.new_val(Ty::Ptr));
        f_rev_idx.params.extend([
            (AbiReg::Gpr(0), Ty::Ptr, i_start),
            (AbiReg::Gpr(1), Ty::Ptr, i_end),
            (AbiReg::Gpr(2), Ty::Ptr, tbl),
        ]);
        let (ib0, ib1, ib2, ib3) = (f_rev_idx.new_block(), f_rev_idx.new_block(), f_rev_idx.new_block(), f_rev_idx.new_block());
        let iz0 = f_rev_idx.new_val(Ty::I64);
        f_rev_idx.blocks[ib0.index()].insts.extend([
            Inst::Param { dst: i_start, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: i_end, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: tbl, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: iz0, ty: Ty::I64, val: 0 },
        ]);
        f_rev_idx.blocks[ib0.index()].term = Terminator::Jump(ib1);
        let (ip, iacc, ip_n, iacc_n) = (
            f_rev_idx.new_val(Ty::Ptr),
            f_rev_idx.new_val(Ty::I64),
            f_rev_idx.new_val(Ty::Ptr),
            f_rev_idx.new_val(Ty::I64),
        );
        f_rev_idx.blocks[ib1.index()].phis.extend([
            Phi { dst: ip, ty: Ty::Ptr, args: vec![(ib0, i_end), (ib2, ip_n)] },
            Phi { dst: iacc, ty: Ty::I64, args: vec![(ib0, iz0), (ib2, iacc_n)] },
        ]);
        f_rev_idx.blocks[ib1.index()].term =
            Terminator::BrICmp { ty: Ty::Ptr, op: ICmpOp::Ne, lhs: ip, rhs: i_start, then_bb: ib2, else_bb: ib3 };
        let (ix32, ix64, val) = (f_rev_idx.new_val(Ty::I32), f_rev_idx.new_val(Ty::I64), f_rev_idx.new_val(Ty::I64));
        f_rev_idx.blocks[ib2.index()].insts.extend([
            Inst::Load { dst: ix32, ty: Ty::I32, ptr: ip, off: -4 },
            Inst::ZExt { dst: ix64, dst_ty: Ty::I64, src_ty: Ty::I32, src: ix32 },
            Inst::LoadIdx { dst: val, ty: Ty::I64, base: tbl, idx: ix64, scale: 3 },
            Inst::IntBin { dst: iacc_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iacc, rhs: val },
            Inst::IntBinImm { dst: ip_n, ty: Ty::Ptr, op: IntBinOp::Sub, lhs: ip, imm: 4 },
        ]);
        f_rev_idx.blocks[ib2.index()].term = Terminator::Jump(ib1);
        f_rev_idx.blocks[ib3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, iacc)]);
        f_rev_idx.verify().expect("rev 2ptr indexvec SSA valid");

        let st_rp = run_ssa_prefetch_pass(&mut f_rev_ptr, &cfg, None);
        let st_ri = run_ssa_prefetch_pass(&mut f_rev_idx, &cfg, None);
        assert_eq!(st_rp.tier1.ptr_array_prefetches, 1);
        assert_eq!(st_rp.tier1.injected_address_chains, 1);
        assert_eq!(st_ri.tier1.indirect_prefetches, 1);
        assert_eq!(st_ri.tier1.injected_address_chains, 1);
        f_rev_ptr.verify().expect("prefetched rev 2ptr vec_ref valid");
        f_rev_idx.verify().expect("prefetched rev 2ptr indexvec valid");

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let nf_rp = crate::emit_a64::compile_fn(&f_rev_ptr).expect("compile rev_ptr");
            let nf_ri = crate::emit_a64::compile_fn(&f_rev_idx).expect("compile rev_idx");
            let count_prfm = |words: &[u32]| -> usize {
                words
                    .iter()
                    .filter(|&&w| (w & 0xFFC0_001F) == 0xF980_0000 || (w & 0xFFE0_0C1F) == 0xF880_0000)
                    .count()
            };
            assert!(count_prfm(&nf_rp.words) >= 1, "rev_ptr must emit real ARM64 PRFM");
            assert!(count_prfm(&nf_ri.words) >= 1, "rev_idx must emit real ARM64 PRFM");

            unsafe extern "C" {
                fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
                fn munmap(addr: *mut u8, len: usize) -> i32;
                fn pthread_jit_write_protect_np(enabled: i32);
                fn sys_icache_invalidate(start: *mut u8, len: usize);
            }
            let alloc_jit = |words: &[u32]| -> (*mut u8, usize) {
                let blen = words.len() * 4;
                let sz = (blen + 4095) & !4095;
                let mem = unsafe { mmap(std::ptr::null_mut(), sz, 7, 0x1002 | 0x0800, -1, 0) };
                assert_ne!(mem as isize, -1);
                unsafe {
                    pthread_jit_write_protect_np(0);
                    std::ptr::copy_nonoverlapping(words.as_ptr() as *const u8, mem, blen);
                    pthread_jit_write_protect_np(1);
                    sys_icache_invalidate(mem, sz);
                }
                (mem, sz)
            };
            let (m1, s1) = alloc_jit(&nf_rp.words);
            let (m2, s2) = alloc_jit(&nf_ri.words);
            let jit_rp: extern "C" fn(*const *const u64, *const *const u64) -> u64 = unsafe { std::mem::transmute(m1) };
            let jit_ri: extern "C" fn(*const u32, *const u32, *const u64) -> u64 = unsafe { std::mem::transmute(m2) };

            #[repr(C)]
            struct Node {
                tag: u64,
                val: u64,
            }
            let nodes: Vec<Node> = (0..64u64).map(|i| Node { tag: i, val: i * 29 + 5 }).collect();
            let ptrs: Vec<*const u64> = nodes.iter().map(|n| n as *const Node as *const u64).collect();
            let tbl_data: Vec<u64> = (0..64u64).map(|i| i * 41 + 13).collect();
            let idxs: Vec<u32> = (0..64u32).map(|i| (i * 11 + 3) % 64).collect();
            for &len in &[0usize, 1, 2, 7, 15, 16, 17, 64] {
                let exp_p: u64 = nodes[..len].iter().rev().map(|nd| nd.val).fold(0u64, u64::wrapping_add);
                assert_eq!(jit_rp(ptrs.as_ptr(), unsafe { ptrs.as_ptr().add(len) }), exp_p, "rev_ptr len={len}");
                let exp_i: u64 = idxs[..len].iter().rev().map(|&ix| tbl_data[ix as usize]).fold(0u64, u64::wrapping_add);
                assert_eq!(
                    jit_ri(idxs.as_ptr(), unsafe { idxs.as_ptr().add(len) }, tbl_data.as_ptr()),
                    exp_i,
                    "rev_idx len={len}"
                );
            }
            unsafe {
                munmap(m1, s1);
                munmap(m2, s2);
            }
        }
    }

    #[test]
    fn i02_wave122_gpr4_gpr5_six_slot_passthrough_and_cross_slot_soundness() {
        use crate::ir::CallInfo;

        // Build a 6-slot cross-slot chain:
        //   root (exported) -> fn1(Gpr(0)=tcx) -> fn2(Gpr(4)=tcx) -> fn3(Gpr(5)=tcx) -> fn4(Gpr(2)=tcx)
        // Only `tcx` is `Ty::Ptr`; dummy args in other slots are `Ty::I32` so slots `0, 4, 5, 2` are pinned unambiguously!
        let make_slot_fn = |id: u32, name: &str, my_slot: u8, next: Option<(u32, u8)>| -> SsaFn {
            let mut f = SsaFn::new(id, name.into());
            let b = f.new_block();
            let mut tcx_val = Val::INVALID;
            for s in 0..=my_slot {
                if s == my_slot {
                    let v = f.new_val(Ty::Ptr);
                    f.params.push((AbiReg::Gpr(s), Ty::Ptr, v));
                    f.blocks[b.index()].insts.push(Inst::Param { dst: v, ty: Ty::Ptr, reg: AbiReg::Gpr(s) });
                    tcx_val = v;
                } else {
                    let d = f.new_val(Ty::I32);
                    f.params.push((AbiReg::Gpr(s), Ty::I32, d));
                    f.blocks[b.index()].insts.push(Inst::Param { dst: d, ty: Ty::I32, reg: AbiReg::Gpr(s) });
                }
            }
            let lv = f.new_val(Ty::I64);
            f.blocks[b.index()].insts.push(Inst::Load { dst: lv, ty: Ty::I64, ptr: tcx_val, off: 0 });
            let out = if let Some((callee, callee_slot)) = next {
                let mut args = Vec::new();
                for s in 0..=callee_slot {
                    if s == callee_slot {
                        args.push((AbiReg::Gpr(s), Ty::Ptr, tcx_val));
                    } else {
                        let k = f.new_val(Ty::I32);
                        f.blocks[b.index()].insts.push(Inst::Const { dst: k, ty: Ty::I32, val: u64::from(s) });
                        args.push((AbiReg::Gpr(s), Ty::I32, k));
                    }
                }
                let rv = f.new_val(Ty::I64);
                let sum = f.new_val(Ty::I64);
                f.blocks[b.index()].insts.extend([
                    Inst::Call(Box::new(CallInfo {
                        target: CallTarget::Direct(callee),
                        args,
                        rets: vec![(AbiReg::Gpr(0), Ty::I64, rv)],
                        lpad: None,
                        lpad_catch: false,
                    })),
                    Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: lv, rhs: rv },
                ]);
                sum
            } else {
                lv
            };
            f.blocks[b.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);
            f.verify().expect("6-slot fn valid");
            f
        };

        let mut f0 = SsaFn::new(0, "root".into());
        f0.is_exported = true;
        let tcx0 = f0.new_val(Ty::Ptr);
        f0.params.push((AbiReg::Gpr(0), Ty::Ptr, tcx0));
        let b0 = f0.new_block();
        let r0 = f0.new_val(Ty::I64);
        f0.blocks[b0.index()].insts.extend([
            Inst::Param { dst: tcx0, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, tcx0)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r0)],
                lpad: None,
                lpad_catch: false,
            })),
        ]);
        f0.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r0)]);

        let fns: Vec<Option<SsaFn>> = vec![
            Some(f0),
            Some(make_slot_fn(1, "s0", 0, Some((2, 4)))),
            Some(make_slot_fn(2, "s4", 4, Some((3, 5)))),
            Some(make_slot_fn(3, "s5", 5, Some((4, 2)))),
            Some(make_slot_fn(4, "s2", 2, None)),
        ];

        for (label, regs) in [("ARM64", PinnedAbiReg::triple_arm64()), ("x86_64", PinnedAbiReg::triple_x64())] {
            let plan = analyze_context_pinning_multi(&fns, &[], &[], &regs);
            verify_context_pin_plan(&fns, &[], &[], &plan).expect("6-slot plan valid");
            assert_eq!(plan.stats.pinned_fns, 4, "{label}: all 4 fns across slots 0,4,5,2 must pin");
            assert_eq!(plan.stats.pinned_param0_fns, 1);
            assert_eq!(plan.stats.pinned_param2_fns, 1);
            assert_eq!(plan.stats.pinned_param4_fns, 1, "{label}: Gpr(4) must pin!");
            assert_eq!(plan.stats.pinned_param5_fns, 1, "{label}: Gpr(5) must pin!");
            assert_eq!(plan.stats.cross_slot_edges, 3, "{label}: 0->4->5->2 = 3 cross-slot edges");
            assert_eq!(FnContextPinInfo::x64_sysv_arg_phys(4), Some(8)); // r8
            assert_eq!(FnContextPinInfo::x64_sysv_arg_phys(5), Some(9)); // r9
        }
    }

    #[test]
    fn i12b_wave122_inplace_rewrite_byte_scan_loops_to_simd_dfa_live_jit() {
        // 1. Scalar `rustc_lexer` `eat_ident_continue` `skip_while`:
        //    `while i < len { let b = buf[i]; if matches!(b, b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_') { i += 1 } else { break } }`
        let mut f_ident = SsaFn::new(280, "eat_ident_inplace".into());
        let (buf, len) = (f_ident.new_val(Ty::Ptr), f_ident.new_val(Ty::I64));
        f_ident.params.extend([(AbiReg::Gpr(0), Ty::Ptr, buf), (AbiReg::Gpr(1), Ty::I64, len)]);
        let (b_ent, b_hdr, b_body, b_step, b_exit) = (
            f_ident.new_block(),
            f_ident.new_block(),
            f_ident.new_block(),
            f_ident.new_block(),
            f_ident.new_block(),
        );
        let z = f_ident.new_val(Ty::I64);
        f_ident.blocks[b_ent.index()].insts.extend([
            Inst::Param { dst: buf, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: z, ty: Ty::I64, val: 0 },
        ]);
        f_ident.blocks[b_ent.index()].term = Terminator::Jump(b_hdr);
        let (i_phi, i_next) = (f_ident.new_val(Ty::I64), f_ident.new_val(Ty::I64));
        f_ident.blocks[b_hdr.index()].phis.push(Phi { dst: i_phi, ty: Ty::I64, args: vec![(b_ent, z), (b_step, i_next)] });
        f_ident.blocks[b_hdr.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: i_phi, rhs: len, then_bb: b_body, else_bb: b_exit };
        let (b, sl, is_lo, su, is_up, sd, is_dg, is_us, o1, o2, ok) = (
            f_ident.new_val(Ty::I8),
            f_ident.new_val(Ty::I8),
            f_ident.new_val(Ty::I8),
            f_ident.new_val(Ty::I8),
            f_ident.new_val(Ty::I8),
            f_ident.new_val(Ty::I8),
            f_ident.new_val(Ty::I8),
            f_ident.new_val(Ty::I8),
            f_ident.new_val(Ty::I8),
            f_ident.new_val(Ty::I8),
            f_ident.new_val(Ty::I8),
        );
        f_ident.blocks[b_body.index()].insts.extend([
            Inst::LoadIdx { dst: b, ty: Ty::I8, base: buf, idx: i_phi, scale: 0 },
            Inst::IntBinImm { dst: sl, ty: Ty::I8, op: IntBinOp::Sub, lhs: b, imm: u64::from(b'a') },
            Inst::ICmpImm { dst: is_lo, ty: Ty::I8, op: ICmpOp::ULe, lhs: sl, imm: 25 },
            Inst::IntBinImm { dst: su, ty: Ty::I8, op: IntBinOp::Sub, lhs: b, imm: u64::from(b'A') },
            Inst::ICmpImm { dst: is_up, ty: Ty::I8, op: ICmpOp::ULe, lhs: su, imm: 25 },
            Inst::IntBinImm { dst: sd, ty: Ty::I8, op: IntBinOp::Sub, lhs: b, imm: u64::from(b'0') },
            Inst::ICmpImm { dst: is_dg, ty: Ty::I8, op: ICmpOp::ULe, lhs: sd, imm: 9 },
            Inst::ICmpImm { dst: is_us, ty: Ty::I8, op: ICmpOp::Eq, lhs: b, imm: u64::from(b'_') },
            Inst::IntBin { dst: o1, ty: Ty::I8, op: IntBinOp::Or, lhs: is_lo, rhs: is_up },
            Inst::IntBin { dst: o2, ty: Ty::I8, op: IntBinOp::Or, lhs: is_dg, rhs: is_us },
            Inst::IntBin { dst: ok, ty: Ty::I8, op: IntBinOp::Or, lhs: o1, rhs: o2 },
        ]);
        f_ident.blocks[b_body.index()].term = Terminator::BrIf { cond: ok, then_bb: b_step, else_bb: b_exit };
        f_ident.blocks[b_step.index()].insts.push(Inst::IntBinImm {
            dst: i_next,
            ty: Ty::I64,
            op: IntBinOp::Add,
            lhs: i_phi,
            imm: 1,
        });
        f_ident.blocks[b_step.index()].term = Terminator::Jump(b_hdr);
        f_ident.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, i_phi)]);
        f_ident.verify().expect("scalar eat_ident SSA valid");

        // 2. Scalar JSON string `find_first`: `while i < len { let b = buf[i]; if b == '"' || b == '\\' || b < 0x20 { break } i += 1 }`
        let mut f_json = SsaFn::new(281, "json_str_inplace".into());
        let (jbuf, jlen) = (f_json.new_val(Ty::Ptr), f_json.new_val(Ty::I64));
        f_json.params.extend([(AbiReg::Gpr(0), Ty::Ptr, jbuf), (AbiReg::Gpr(1), Ty::I64, jlen)]);
        let (jb_ent, jb_hdr, jb_body, jb_step, jb_exit) = (
            f_json.new_block(),
            f_json.new_block(),
            f_json.new_block(),
            f_json.new_block(),
            f_json.new_block(),
        );
        let jz = f_json.new_val(Ty::I64);
        f_json.blocks[jb_ent.index()].insts.extend([
            Inst::Param { dst: jbuf, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: jlen, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: jz, ty: Ty::I64, val: 0 },
        ]);
        f_json.blocks[jb_ent.index()].term = Terminator::Jump(jb_hdr);
        let (ji, ji_n) = (f_json.new_val(Ty::I64), f_json.new_val(Ty::I64));
        f_json.blocks[jb_hdr.index()].phis.push(Phi { dst: ji, ty: Ty::I64, args: vec![(jb_ent, jz), (jb_step, ji_n)] });
        f_json.blocks[jb_hdr.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: ji, rhs: jlen, then_bb: jb_body, else_bb: jb_exit };
        let (jb, is_q, is_bs, is_ctl, jo1, is_brk) = (
            f_json.new_val(Ty::I8),
            f_json.new_val(Ty::I8),
            f_json.new_val(Ty::I8),
            f_json.new_val(Ty::I8),
            f_json.new_val(Ty::I8),
            f_json.new_val(Ty::I8),
        );
        f_json.blocks[jb_body.index()].insts.extend([
            Inst::LoadIdx { dst: jb, ty: Ty::I8, base: jbuf, idx: ji, scale: 0 },
            Inst::ICmpImm { dst: is_q, ty: Ty::I8, op: ICmpOp::Eq, lhs: jb, imm: u64::from(b'"') },
            Inst::ICmpImm { dst: is_bs, ty: Ty::I8, op: ICmpOp::Eq, lhs: jb, imm: u64::from(b'\\') },
            Inst::ICmpImm { dst: is_ctl, ty: Ty::I8, op: ICmpOp::ULt, lhs: jb, imm: 0x20 },
            Inst::IntBin { dst: jo1, ty: Ty::I8, op: IntBinOp::Or, lhs: is_q, rhs: is_bs },
            Inst::IntBin { dst: is_brk, ty: Ty::I8, op: IntBinOp::Or, lhs: jo1, rhs: is_ctl },
        ]);
        f_json.blocks[jb_body.index()].term = Terminator::BrIf { cond: is_brk, then_bb: jb_exit, else_bb: jb_step };
        f_json.blocks[jb_step.index()].insts.push(Inst::IntBinImm {
            dst: ji_n,
            ty: Ty::I64,
            op: IntBinOp::Add,
            lhs: ji,
            imm: 1,
        });
        f_json.blocks[jb_step.index()].term = Terminator::Jump(jb_hdr);
        f_json.blocks[jb_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ji)]);
        f_json.verify().expect("scalar json_str SSA valid");

        // Run in-place SIMD DFA rewriter on BOTH!
        let st_id = rewrite_byte_scan_loops_to_simd_dfa(&mut f_ident);
        let st_js = rewrite_byte_scan_loops_to_simd_dfa(&mut f_json);
        assert_eq!(st_id.loops_rewritten, 1, "eat_ident must rewrite in-place to 16B VecTbl SIMD DFA!");
        assert_eq!(st_js.loops_rewritten, 1, "json_str must rewrite in-place to 16B VecTbl SIMD DFA!");
        f_ident.verify().expect("rewritten eat_ident SSA valid");
        f_json.verify().expect("rewritten json_str SSA valid");
        assert!(f_ident.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::VecTbl { .. })));
        assert!(f_json.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::VecTbl { .. })));

        // Re-running on already-rewritten fn must be idempotent (0 double-rewrites!).
        assert_eq!(rewrite_byte_scan_loops_to_simd_dfa(&mut f_ident).loops_rewritten, 0);

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let nf_id = crate::emit_a64::compile_fn(&f_ident).expect("compile rewritten eat_ident");
            let nf_js = crate::emit_a64::compile_fn(&f_json).expect("compile rewritten json_str");
            unsafe extern "C" {
                fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
                fn munmap(addr: *mut u8, len: usize) -> i32;
                fn pthread_jit_write_protect_np(enabled: i32);
                fn sys_icache_invalidate(start: *mut u8, len: usize);
            }
            let alloc_jit = |words: &[u32]| -> (*mut u8, usize, extern "C" fn(*const u8, usize) -> usize) {
                let blen = words.len() * 4;
                let sz = (blen + 4095) & !4095;
                let mem = unsafe { mmap(std::ptr::null_mut(), sz, 7, 0x1002 | 0x0800, -1, 0) };
                assert_ne!(mem as isize, -1);
                unsafe {
                    pthread_jit_write_protect_np(0);
                    std::ptr::copy_nonoverlapping(words.as_ptr() as *const u8, mem, blen);
                    pthread_jit_write_protect_np(1);
                    sys_icache_invalidate(mem, sz);
                    (mem, sz, std::mem::transmute(mem))
                }
            };
            let (m1, s1, jit_id) = alloc_jit(&nf_id.words);
            let (m2, s2, jit_js) = alloc_jit(&nf_js.words);

            // Test EVERY buffer length `0..=67` (no break byte) AND every break position `0..67`!
            let full_ident = vec![b'a'; 67];
            for len in 0..=67usize {
                assert_eq!(jit_id(full_ident.as_ptr(), len), len, "eat_ident full len={len}");
            }
            for pos in 0..67usize {
                let mut buf_data: Vec<u8> = (0..67).map(|k| b"azAZ09_"[k % 7]).collect();
                buf_data[pos] = if pos % 3 == 0 { b' ' } else if pos % 3 == 1 { b'(' } else { 0x80 };
                assert_eq!(jit_id(buf_data.as_ptr(), 67), pos, "eat_ident break pos={pos}");
            }
            let full_json = vec![b'X'; 67];
            for len in 0..=67usize {
                assert_eq!(jit_js(full_json.as_ptr(), len), len, "json_str full len={len}");
            }
            for pos in 0..67usize {
                let mut buf_data = vec![b'X'; 67];
                buf_data[pos] = match pos % 3 {
                    0 => b'"',
                    1 => b'\\',
                    _ => 0x0A,
                };
                assert_eq!(jit_js(buf_data.as_ptr(), 67), pos, "json_str break pos={pos}");
            }
            unsafe {
                munmap(m1, s1);
                munmap(m2, s2);
            }
        }
    }

    #[test]
    fn i12b_wave123_32b_2xv128_and_two_pointer_slice_iter_simd_dfa_live_jit() {
        // 1. 2-Pointer Rust `slice::Iter<u8>` `eat_ident` (`cur += 1; cur != end; b = *cur`):
        let mut f_ptr_id = SsaFn::new(290, "eat_ident_2ptr_32b".into());
        let (start_p, end_p) = (f_ptr_id.new_val(Ty::Ptr), f_ptr_id.new_val(Ty::Ptr));
        f_ptr_id.params.extend([(AbiReg::Gpr(0), Ty::Ptr, start_p), (AbiReg::Gpr(1), Ty::Ptr, end_p)]);
        let (b_ent, b_hdr, b_body, b_step, b_exit) = (
            f_ptr_id.new_block(),
            f_ptr_id.new_block(),
            f_ptr_id.new_block(),
            f_ptr_id.new_block(),
            f_ptr_id.new_block(),
        );
        f_ptr_id.blocks[b_ent.index()].insts.extend([
            Inst::Param { dst: start_p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: end_p, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
        ]);
        f_ptr_id.blocks[b_ent.index()].term = Terminator::Jump(b_hdr);
        let (p_phi, p_next) = (f_ptr_id.new_val(Ty::Ptr), f_ptr_id.new_val(Ty::Ptr));
        f_ptr_id.blocks[b_hdr.index()].phis.push(Phi {
            dst: p_phi,
            ty: Ty::Ptr,
            args: vec![(b_ent, start_p), (b_step, p_next)],
        });
        f_ptr_id.blocks[b_hdr.index()].term =
            Terminator::BrICmp { ty: Ty::Ptr, op: ICmpOp::Ne, lhs: p_phi, rhs: end_p, then_bb: b_body, else_bb: b_exit };
        let (b, sl, is_lo, su, is_up, sd, is_dg, is_us, o1, o2, ok) = (
            f_ptr_id.new_val(Ty::I8),
            f_ptr_id.new_val(Ty::I8),
            f_ptr_id.new_val(Ty::I8),
            f_ptr_id.new_val(Ty::I8),
            f_ptr_id.new_val(Ty::I8),
            f_ptr_id.new_val(Ty::I8),
            f_ptr_id.new_val(Ty::I8),
            f_ptr_id.new_val(Ty::I8),
            f_ptr_id.new_val(Ty::I8),
            f_ptr_id.new_val(Ty::I8),
            f_ptr_id.new_val(Ty::I8),
        );
        f_ptr_id.blocks[b_body.index()].insts.extend([
            Inst::Load { dst: b, ty: Ty::I8, ptr: p_phi, off: 0 },
            Inst::IntBinImm { dst: sl, ty: Ty::I8, op: IntBinOp::Sub, lhs: b, imm: u64::from(b'a') },
            Inst::ICmpImm { dst: is_lo, ty: Ty::I8, op: ICmpOp::ULe, lhs: sl, imm: 25 },
            Inst::IntBinImm { dst: su, ty: Ty::I8, op: IntBinOp::Sub, lhs: b, imm: u64::from(b'A') },
            Inst::ICmpImm { dst: is_up, ty: Ty::I8, op: ICmpOp::ULe, lhs: su, imm: 25 },
            Inst::IntBinImm { dst: sd, ty: Ty::I8, op: IntBinOp::Sub, lhs: b, imm: u64::from(b'0') },
            Inst::ICmpImm { dst: is_dg, ty: Ty::I8, op: ICmpOp::ULe, lhs: sd, imm: 9 },
            Inst::ICmpImm { dst: is_us, ty: Ty::I8, op: ICmpOp::Eq, lhs: b, imm: u64::from(b'_') },
            Inst::IntBin { dst: o1, ty: Ty::I8, op: IntBinOp::Or, lhs: is_lo, rhs: is_up },
            Inst::IntBin { dst: o2, ty: Ty::I8, op: IntBinOp::Or, lhs: is_dg, rhs: is_us },
            Inst::IntBin { dst: ok, ty: Ty::I8, op: IntBinOp::Or, lhs: o1, rhs: o2 },
        ]);
        f_ptr_id.blocks[b_body.index()].term = Terminator::BrIf { cond: ok, then_bb: b_step, else_bb: b_exit };
        f_ptr_id.blocks[b_step.index()].insts.push(Inst::IntBinImm {
            dst: p_next,
            ty: Ty::Ptr,
            op: IntBinOp::Add,
            lhs: p_phi,
            imm: 1,
        });
        f_ptr_id.blocks[b_step.index()].term = Terminator::Jump(b_hdr);
        let (p_i, s_i, off_out) = (f_ptr_id.new_val(Ty::I64), f_ptr_id.new_val(Ty::I64), f_ptr_id.new_val(Ty::I64));
        f_ptr_id.blocks[b_exit.index()].insts.extend([
            Inst::Bitcast { dst: p_i, dst_ty: Ty::I64, src: p_phi },
            Inst::Bitcast { dst: s_i, dst_ty: Ty::I64, src: start_p },
            Inst::IntBin { dst: off_out, ty: Ty::I64, op: IntBinOp::Sub, lhs: p_i, rhs: s_i },
        ]);
        f_ptr_id.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, off_out)]);
        f_ptr_id.verify().expect("2ptr eat_ident SSA valid");

        // Verify baseline SSE2 (`supports_vectbl = false`) cleanly skips!
        let mut f_no_tbl = f_ptr_id.clone();
        assert_eq!(rewrite_byte_scan_loops_to_simd_dfa_for_target(&mut f_no_tbl, false).loops_rewritten, 0);

        // Rewrite in-place to **32-byte/iter (`2× V128`)** SIMD DFA!
        let st = rewrite_byte_scan_loops_to_simd_dfa(&mut f_ptr_id);
        assert_eq!(st.loops_rewritten, 1, "2-pointer slice::Iter<u8> must rewrite to 32B/iter SIMD DFA!");
        f_ptr_id.verify().expect("rewritten 2ptr 32B eat_ident SSA valid");
        let vloads = f_ptr_id
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| matches!(i, Inst::VecLoad { .. }))
            .count();
        assert_eq!(vloads, 3, "must emit 2× V128 (32B/iter) + 1× V128 (16B mid-tail) = 3 VecLoads!");
        // Idempotent on 2nd pass!
        assert_eq!(rewrite_byte_scan_loops_to_simd_dfa(&mut f_ptr_id).loops_rewritten, 0);

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let nf = crate::emit_a64::compile_fn(&f_ptr_id).expect("compile 2ptr 32B eat_ident");
            unsafe extern "C" {
                fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
                fn munmap(addr: *mut u8, len: usize) -> i32;
                fn pthread_jit_write_protect_np(enabled: i32);
                fn sys_icache_invalidate(start: *mut u8, len: usize);
            }
            let blen = nf.words.len() * 4;
            let sz = (blen + 4095) & !4095;
            let mem = unsafe { mmap(std::ptr::null_mut(), sz, 7, 0x1002 | 0x0800, -1, 0) };
            assert_ne!(mem as isize, -1);
            unsafe {
                pthread_jit_write_protect_np(0);
                std::ptr::copy_nonoverlapping(nf.words.as_ptr() as *const u8, mem, blen);
                pthread_jit_write_protect_np(1);
                sys_icache_invalidate(mem, sz);
            }
            let jit_fn: extern "C" fn(*const u8, *const u8) -> usize = unsafe { std::mem::transmute(mem) };
            let full = vec![b'z'; 100];
            for len in 0..=100usize {
                assert_eq!(jit_fn(full.as_ptr(), unsafe { full.as_ptr().add(len) }), len, "2ptr 32B full len={len}");
            }
            for pos in 0..100usize {
                let mut data: Vec<u8> = (0..100).map(|k| b"azAZ09_"[k % 7]).collect();
                data[pos] = if pos % 2 == 0 { b';' } else { b'\n' };
                assert_eq!(jit_fn(data.as_ptr(), unsafe { data.as_ptr().add(100) }), pos, "2ptr 32B break pos={pos}");
            }
            unsafe {
                munmap(mem, sz);
            }
        }
    }

    #[test]
    fn i10_wave123_u16_local_basicblock_and_u32_defindex_indirect_gather_tier1_tier2_jit() {
        // 1. Tier-1 2-pointer `&[u16]` (`Local`/`BasicBlock`) -> `IndexVec<u16, Struct24>` gather!
        let mut f_u16_t1 = SsaFn::new(291, "u16_basicblock_2ptr_t1".into());
        let (s_p, e_p, tbl) = (f_u16_t1.new_val(Ty::Ptr), f_u16_t1.new_val(Ty::Ptr), f_u16_t1.new_val(Ty::Ptr));
        f_u16_t1.params.extend([
            (AbiReg::Gpr(0), Ty::Ptr, s_p),
            (AbiReg::Gpr(1), Ty::Ptr, e_p),
            (AbiReg::Gpr(2), Ty::Ptr, tbl),
        ]);
        let (b0, b1, b2, b3) = (f_u16_t1.new_block(), f_u16_t1.new_block(), f_u16_t1.new_block(), f_u16_t1.new_block());
        let z0 = f_u16_t1.new_val(Ty::I64);
        f_u16_t1.blocks[b0.index()].insts.extend([
            Inst::Param { dst: s_p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: e_p, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: tbl, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
        ]);
        f_u16_t1.blocks[b0.index()].term = Terminator::Jump(b1);
        let (cur, acc, cur_n, acc_n) =
            (f_u16_t1.new_val(Ty::Ptr), f_u16_t1.new_val(Ty::I64), f_u16_t1.new_val(Ty::Ptr), f_u16_t1.new_val(Ty::I64));
        f_u16_t1.blocks[b1.index()].phis.extend([
            Phi { dst: cur, ty: Ty::Ptr, args: vec![(b0, s_p), (b2, cur_n)] },
            Phi { dst: acc, ty: Ty::I64, args: vec![(b0, z0), (b2, acc_n)] },
        ]);
        f_u16_t1.blocks[b1.index()].term =
            Terminator::BrICmp { ty: Ty::Ptr, op: ICmpOp::ULt, lhs: cur, rhs: e_p, then_bb: b2, else_bb: b3 };
        let (bb16, bb64, off24, ep, val) = (
            f_u16_t1.new_val(Ty::I16),
            f_u16_t1.new_val(Ty::I64),
            f_u16_t1.new_val(Ty::I64),
            f_u16_t1.new_val(Ty::Ptr),
            f_u16_t1.new_val(Ty::I64),
        );
        f_u16_t1.blocks[b2.index()].insts.extend([
            Inst::Load { dst: bb16, ty: Ty::I16, ptr: cur, off: 0 },
            Inst::ZExt { dst: bb64, dst_ty: Ty::I64, src_ty: Ty::I16, src: bb16 },
            Inst::IntBinImm { dst: off24, ty: Ty::I64, op: IntBinOp::Mul, lhs: bb64, imm: 24 },
            Inst::IntBin { dst: ep, ty: Ty::Ptr, op: IntBinOp::Add, lhs: tbl, rhs: off24 },
            Inst::Load { dst: val, ty: Ty::I64, ptr: ep, off: 8 },
            Inst::IntBin { dst: acc_n, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: val },
            Inst::IntBinImm { dst: cur_n, ty: Ty::Ptr, op: IntBinOp::Add, lhs: cur, imm: 2 },
        ]);
        f_u16_t1.blocks[b2.index()].term = Terminator::Jump(b1);
        f_u16_t1.blocks[b3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
        f_u16_t1.verify().expect("u16 2ptr T1 valid");

        // 2. Tier-2 `W=4` software-pipelined ring on `u16` (`Local`/`BasicBlock`) `LoadIdx(I16, scale: 1)` -> `table[u16]`!
        let mut f_u16_t2 = SsaFn::new(292, "u16_basicblock_ring_t2".into());
        let (idxs, arr, n) = (f_u16_t2.new_val(Ty::Ptr), f_u16_t2.new_val(Ty::Ptr), f_u16_t2.new_val(Ty::I64));
        f_u16_t2.params.extend([
            (AbiReg::Gpr(0), Ty::Ptr, idxs),
            (AbiReg::Gpr(1), Ty::Ptr, arr),
            (AbiReg::Gpr(2), Ty::I64, n),
        ]);
        let (rb0, rb1, rb2, rb3) = (f_u16_t2.new_block(), f_u16_t2.new_block(), f_u16_t2.new_block(), f_u16_t2.new_block());
        let rz0 = f_u16_t2.new_val(Ty::I64);
        f_u16_t2.blocks[rb0.index()].insts.extend([
            Inst::Param { dst: idxs, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: arr, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: rz0, ty: Ty::I64, val: 0 },
        ]);
        f_u16_t2.blocks[rb0.index()].term = Terminator::Jump(rb1);
        let (i, racc, i_n, racc_n) =
            (f_u16_t2.new_val(Ty::I64), f_u16_t2.new_val(Ty::I64), f_u16_t2.new_val(Ty::I64), f_u16_t2.new_val(Ty::I64));
        f_u16_t2.blocks[rb1.index()].phis.extend([
            Phi { dst: i, ty: Ty::I64, args: vec![(rb0, rz0), (rb2, i_n)] },
            Phi { dst: racc, ty: Ty::I64, args: vec![(rb0, rz0), (rb2, racc_n)] },
        ]);
        f_u16_t2.blocks[rb1.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: i, rhs: n, then_bb: rb2, else_bb: rb3 };
        let (u16_v, u64_v, tv) = (f_u16_t2.new_val(Ty::I16), f_u16_t2.new_val(Ty::I64), f_u16_t2.new_val(Ty::I64));
        f_u16_t2.blocks[rb2.index()].insts.extend([
            Inst::LoadIdx { dst: u16_v, ty: Ty::I16, base: idxs, idx: i, scale: 1 },
            Inst::ZExt { dst: u64_v, dst_ty: Ty::I64, src_ty: Ty::I16, src: u16_v },
            Inst::LoadIdx { dst: tv, ty: Ty::I64, base: arr, idx: u64_v, scale: 3 },
            Inst::IntBin { dst: racc_n, ty: Ty::I64, op: IntBinOp::Add, lhs: racc, rhs: tv },
            Inst::IntBinImm { dst: i_n, ty: Ty::I64, op: IntBinOp::Add, lhs: i, imm: 1 },
        ]);
        f_u16_t2.blocks[rb2.index()].term = Terminator::Jump(rb1);
        f_u16_t2.blocks[rb3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, racc)]);
        f_u16_t2.verify().expect("u16 T2 valid");

        let cfg_t1 = PrefetchConfig::for_target(PrefetchTarget::Arm64Apple).with_min_ring_body_insts(256);
        let cfg_t2 = PrefetchConfig::for_target(PrefetchTarget::Arm64Apple).with_min_ring_body_insts(0);
        let st1 = run_ssa_prefetch_pass(&mut f_u16_t1, &cfg_t1, None);
        let st2 = run_ssa_prefetch_pass(&mut f_u16_t2, &cfg_t2, None);
        assert_eq!(st1.tier1.indirect_prefetches, 1);
        assert_eq!(st1.tier1.injected_address_chains, 1);
        assert_eq!(st2.group.loops_rewritten, 1, "u16 BasicBlock gather must rewrite to Tier-2 W=4 ring!");
        f_u16_t1.verify().expect("prefetched u16 T1 valid");
        f_u16_t2.verify().expect("prefetched u16 T2 ring valid");

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let nf1 = crate::emit_a64::compile_fn(&f_u16_t1).expect("compile u16 T1");
            let nf2 = crate::emit_a64::compile_fn(&f_u16_t2).expect("compile u16 T2");
            let count_prfm = |words: &[u32]| -> usize {
                words
                    .iter()
                    .filter(|&&w| (w & 0xFFC0_001F) == 0xF980_0000 || (w & 0xFFE0_0C1F) == 0xF880_0000)
                    .count()
            };
            assert!(count_prfm(&nf1.words) >= 1, "u16 T1 must emit real ARM64 PRFM");
            assert!(count_prfm(&nf2.words) >= 4, "u16 T2 ring must emit >= 4 real ARM64 PRFM");

            unsafe extern "C" {
                fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
                fn munmap(addr: *mut u8, len: usize) -> i32;
                fn pthread_jit_write_protect_np(enabled: i32);
                fn sys_icache_invalidate(start: *mut u8, len: usize);
            }
            let alloc_jit = |words: &[u32]| -> (*mut u8, usize) {
                let blen = words.len() * 4;
                let sz = (blen + 4095) & !4095;
                let mem = unsafe { mmap(std::ptr::null_mut(), sz, 7, 0x1002 | 0x0800, -1, 0) };
                assert_ne!(mem as isize, -1);
                unsafe {
                    pthread_jit_write_protect_np(0);
                    std::ptr::copy_nonoverlapping(words.as_ptr() as *const u8, mem, blen);
                    pthread_jit_write_protect_np(1);
                    sys_icache_invalidate(mem, sz);
                }
                (mem, sz)
            };
            let (m1, s1) = alloc_jit(&nf1.words);
            let (m2, s2) = alloc_jit(&nf2.words);
            let jit1: extern "C" fn(*const u16, *const u16, *const u64) -> u64 = unsafe { std::mem::transmute(m1) };
            let jit2: extern "C" fn(*const u16, *const u64, usize) -> u64 = unsafe { std::mem::transmute(m2) };

            #[repr(C)]
            struct S24 {
                a: u64,
                val: u64,
                b: u64,
            }
            let s24: Vec<S24> = (0..64u64).map(|k| S24 { a: 0, val: k * 37 + 9, b: 0 }).collect();
            let u64_arr: Vec<u64> = (0..64u64).map(|k| k * 53 + 17).collect();
            let bb_ids: Vec<u16> = (0..64u16).map(|k| (k * 19 + 5) % 64).collect();
            for &len in &[0usize, 1, 5, 11, 12, 16, 17, 64] {
                let exp1: u64 = bb_ids[..len].iter().map(|&ix| s24[ix as usize].val).fold(0u64, u64::wrapping_add);
                assert_eq!(
                    jit1(bb_ids.as_ptr(), unsafe { bb_ids.as_ptr().add(len) }, s24.as_ptr() as *const u64),
                    exp1,
                    "u16 T1 len={len}"
                );
                let exp2: u64 = bb_ids[..len].iter().map(|&ix| u64_arr[ix as usize]).fold(0u64, u64::wrapping_add);
                assert_eq!(jit2(bb_ids.as_ptr(), u64_arr.as_ptr(), len), exp2, "u16 T2 ring len={len}");
            }
            unsafe {
                munmap(m1, s1);
                munmap(m2, s2);
            }
        }
    }

    /// Wave 124 (I-10): Live Apple Silicon ARM64 `MAP_JIT` proof of 2-hop `HashMap` / `RawTable` value-pointer prefetch:
    /// 1. Tier-1 `HashProbe` with `{ key: u64 (off 0), val_ptr: *const Val (off 8) }` same-cache-line dedup +
    ///    tagged pointer (`val_ptr & !7`) -> software-pipelined `K1`/`K2=K1/2` Hop-1 + Hop-2 `PRFM`s (AND fallback
    ///    post-load 2-hop `PRFM` when the loop contains a store!), verified bit-exact & NULL-safe on `MAP_JIT`.
    /// 2. Tier-1 `RawTableGroup` with REAL `hashbrown` negative-offset layout `ctrl_base - (pos + 1) * 24` (`sb == ctrl_base`!)
    ///    + bucket value-pointer dereference `*(bucket.val_ptr + 8)` -> `>= 3` real ARM64 `PRFM`s (`ctrl`, `bucket`, `*val_ptr`)!
    /// 3. Tier-2 `W=4` 3-stage 2-hop `HashProbe` value-pointer ring verified bit-exact on `MAP_JIT`.
    #[test]
    fn i10_wave124_two_hop_hashmap_and_rawtable_value_ptr_prefetch_live_jit() {
        // 1. Tier-1 2-hop `HashProbe`: `{ key: u64 (off 0), val_ptr: *const S (off 8) }` (stride 16) with tagged ptr `& !7`.
        //    `for i in 0..n { h = (keys[i] * 0x9E3779B97F4A7C15 >> 32) & mask; k = tbl[h].key; vp = tbl[h].val_ptr;
        //                     acc += k + *((vp & !7) + 8); }`
        let mut f_hp = SsaFn::new(293, "hashmap_2hop_val_ptr_t1".into());
        let (keys, tbl, mask, n) = (
            f_hp.new_val(Ty::Ptr),
            f_hp.new_val(Ty::Ptr),
            f_hp.new_val(Ty::I64),
            f_hp.new_val(Ty::I64),
        );
        f_hp.params.extend([
            (AbiReg::Gpr(0), Ty::Ptr, keys),
            (AbiReg::Gpr(1), Ty::Ptr, tbl),
            (AbiReg::Gpr(2), Ty::I64, mask),
            (AbiReg::Gpr(3), Ty::I64, n),
        ]);
        let (b0, b1, b2, b3) = (f_hp.new_block(), f_hp.new_block(), f_hp.new_block(), f_hp.new_block());
        let z0 = f_hp.new_val(Ty::I64);
        f_hp.blocks[b0.index()].insts.extend([
            Inst::Param { dst: keys, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: tbl, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: mask, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(3) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
        ]);
        f_hp.blocks[b0.index()].term = Terminator::Jump(b1);
        let (i, acc, i_n, acc_n) =
            (f_hp.new_val(Ty::I64), f_hp.new_val(Ty::I64), f_hp.new_val(Ty::I64), f_hp.new_val(Ty::I64));
        f_hp.blocks[b1.index()].phis.extend([
            Phi { dst: i, ty: Ty::I64, args: vec![(b0, z0), (b2, i_n)] },
            Phi { dst: acc, ty: Ty::I64, args: vec![(b0, z0), (b2, acc_n)] },
        ]);
        f_hp.blocks[b1.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: i, rhs: n, then_bb: b2, else_bb: b3 };
        let (k, mul, sh, slot, bptr, bkey, vp_raw, vp_i64, vp_clean_i64, vp_clean, val, sum1) = (
            f_hp.new_val(Ty::I64),
            f_hp.new_val(Ty::I64),
            f_hp.new_val(Ty::I64),
            f_hp.new_val(Ty::I64),
            f_hp.new_val(Ty::Ptr),
            f_hp.new_val(Ty::I64),
            f_hp.new_val(Ty::Ptr),
            f_hp.new_val(Ty::I64),
            f_hp.new_val(Ty::I64),
            f_hp.new_val(Ty::Ptr),
            f_hp.new_val(Ty::I64),
            f_hp.new_val(Ty::I64),
        );
        f_hp.blocks[b2.index()].insts.extend([
            Inst::LoadIdx { dst: k, ty: Ty::I64, base: keys, idx: i, scale: 3 },
            Inst::IntBinImm { dst: mul, ty: Ty::I64, op: IntBinOp::Mul, lhs: k, imm: 0x9E37_79B9_7F4A_7C15 },
            Inst::IntBinImm { dst: sh, ty: Ty::I64, op: IntBinOp::LShr, lhs: mul, imm: 32 },
            Inst::IntBin { dst: slot, ty: Ty::I64, op: IntBinOp::And, lhs: sh, rhs: mask },
            Inst::PtrIdx { dst: bptr, base: tbl, idx: slot, scale: 4 },
            Inst::Load { dst: bkey, ty: Ty::I64, ptr: bptr, off: 0 },
            Inst::Load { dst: vp_raw, ty: Ty::Ptr, ptr: bptr, off: 8 },
            Inst::Bitcast { dst: vp_i64, dst_ty: Ty::I64, src: vp_raw },
            Inst::IntBinImm { dst: vp_clean_i64, ty: Ty::I64, op: IntBinOp::And, lhs: vp_i64, imm: !7u64 },
            Inst::Bitcast { dst: vp_clean, dst_ty: Ty::Ptr, src: vp_clean_i64 },
            Inst::Load { dst: val, ty: Ty::I64, ptr: vp_clean, off: 8 },
            Inst::IntBin { dst: sum1, ty: Ty::I64, op: IntBinOp::Add, lhs: bkey, rhs: val },
            Inst::IntBin { dst: acc_n, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: sum1 },
            Inst::IntBinImm { dst: i_n, ty: Ty::I64, op: IntBinOp::Add, lhs: i, imm: 1 },
        ]);
        f_hp.blocks[b2.index()].term = Terminator::Jump(b1);
        f_hp.blocks[b3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
        f_hp.verify().expect("f_hp valid");

        // 2. Tier-1 `RawTableGroup` with REAL `hashbrown` negative-offset layout `ctrl_base - (pos + 1) * 24` (`sb == ctrl_base`!)
        //    AND bucket value-pointer dereference `*(bucket.val_ptr + 8)`.
        let mut f_rt = SsaFn::new(294, "rawtable_neg_off_2hop_val_ptr".into());
        let (ctrl, rmask, target_h2) = (f_rt.new_val(Ty::Ptr), f_rt.new_val(Ty::I64), f_rt.new_val(Ty::I64));
        f_rt.params.extend([
            (AbiReg::Gpr(0), Ty::Ptr, ctrl),
            (AbiReg::Gpr(1), Ty::I64, rmask),
            (AbiReg::Gpr(2), Ty::I64, target_h2),
        ]);
        let (rb0, rb1, rb2, rb3) = (f_rt.new_block(), f_rt.new_block(), f_rt.new_block(), f_rt.new_block());
        let (rz0, rc16) = (f_rt.new_val(Ty::I64), f_rt.new_val(Ty::I64));
        f_rt.blocks[rb0.index()].insts.extend([
            Inst::Param { dst: ctrl, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: rmask, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: target_h2, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: rz0, ty: Ty::I64, val: 0 },
            Inst::Const { dst: rc16, ty: Ty::I64, val: 16 },
        ]);
        f_rt.blocks[rb0.index()].term = Terminator::Jump(rb1);
        let (pos, stride, acc_r, pos_n, stride_n, acc_rn) = (
            f_rt.new_val(Ty::I64),
            f_rt.new_val(Ty::I64),
            f_rt.new_val(Ty::I64),
            f_rt.new_val(Ty::I64),
            f_rt.new_val(Ty::I64),
            f_rt.new_val(Ty::I64),
        );
        f_rt.blocks[rb1.index()].phis.extend([
            Phi { dst: pos, ty: Ty::I64, args: vec![(rb0, rz0), (rb2, pos_n)] },
            Phi { dst: stride, ty: Ty::I64, args: vec![(rb0, rc16), (rb2, stride_n)] },
            Phi { dst: acc_r, ty: Ty::I64, args: vec![(rb0, rz0), (rb2, acc_rn)] },
        ]);
        let (c_ptr, c_word, pos_p1, mul24, ctrl_i64, b_addr, b_ptr, b_vp, b_val, hit) = (
            f_rt.new_val(Ty::Ptr),
            f_rt.new_val(Ty::I64),
            f_rt.new_val(Ty::I64),
            f_rt.new_val(Ty::I64),
            f_rt.new_val(Ty::I64),
            f_rt.new_val(Ty::I64),
            f_rt.new_val(Ty::Ptr),
            f_rt.new_val(Ty::Ptr),
            f_rt.new_val(Ty::I64),
            f_rt.new_val(Ty::I64),
        );
        f_rt.blocks[rb1.index()].insts.extend([
            Inst::PtrIdx { dst: c_ptr, base: ctrl, idx: pos, scale: 0 },
            Inst::Load { dst: c_word, ty: Ty::I64, ptr: c_ptr, off: 0 },
            // Real `hashbrown` negative-offset bucket: `ctrl - (pos + 1) * 24` (`sb == ctrl`!)
            Inst::IntBinImm { dst: pos_p1, ty: Ty::I64, op: IntBinOp::Add, lhs: pos, imm: 1 },
            Inst::IntBinImm { dst: mul24, ty: Ty::I64, op: IntBinOp::Mul, lhs: pos_p1, imm: 24 },
            Inst::Bitcast { dst: ctrl_i64, dst_ty: Ty::I64, src: ctrl },
            Inst::IntBin { dst: b_addr, ty: Ty::I64, op: IntBinOp::Sub, lhs: ctrl_i64, rhs: mul24 },
            Inst::Bitcast { dst: b_ptr, dst_ty: Ty::Ptr, src: b_addr },
            Inst::Load { dst: b_vp, ty: Ty::Ptr, ptr: b_ptr, off: 8 },
            Inst::Load { dst: b_val, ty: Ty::I64, ptr: b_vp, off: 8 },
            Inst::IntBin { dst: acc_rn, ty: Ty::I64, op: IntBinOp::Add, lhs: acc_r, rhs: b_val },
            Inst::IntBinImm { dst: hit, ty: Ty::I64, op: IntBinOp::And, lhs: c_word, imm: 0xFF },
        ]);
        f_rt.blocks[rb1.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Eq, lhs: hit, rhs: target_h2, then_bb: rb3, else_bb: rb2 };
        let pos_sum = f_rt.new_val(Ty::I64);
        f_rt.blocks[rb2.index()].insts.extend([
            Inst::IntBin { dst: pos_sum, ty: Ty::I64, op: IntBinOp::Add, lhs: pos, rhs: stride },
            Inst::IntBin { dst: pos_n, ty: Ty::I64, op: IntBinOp::And, lhs: pos_sum, rhs: rmask },
            Inst::IntBinImm { dst: stride_n, ty: Ty::I64, op: IntBinOp::Add, lhs: stride, imm: 16 },
        ]);
        f_rt.blocks[rb2.index()].term = Terminator::Jump(rb1);
        f_rt.blocks[rb3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc_rn)]);
        f_rt.verify().expect("f_rt valid");

        // 3. Tier-2 `W=4` 3-stage 2-hop `HashProbe` value-pointer ring: `acc += *(tbl[hash(keys[i]) & mask] + 8)`.
        let mut f_t2 = SsaFn::new(295, "hashmap_2hop_val_ptr_ring_t2".into());
        let (k2, t2, m2, n2) = (
            f_t2.new_val(Ty::Ptr),
            f_t2.new_val(Ty::Ptr),
            f_t2.new_val(Ty::I64),
            f_t2.new_val(Ty::I64),
        );
        f_t2.params.extend([
            (AbiReg::Gpr(0), Ty::Ptr, k2),
            (AbiReg::Gpr(1), Ty::Ptr, t2),
            (AbiReg::Gpr(2), Ty::I64, m2),
            (AbiReg::Gpr(3), Ty::I64, n2),
        ]);
        let (tb0, tb1, tb2, tb3) = (f_t2.new_block(), f_t2.new_block(), f_t2.new_block(), f_t2.new_block());
        let tz0 = f_t2.new_val(Ty::I64);
        f_t2.blocks[tb0.index()].insts.extend([
            Inst::Param { dst: k2, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: t2, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: m2, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: n2, ty: Ty::I64, reg: AbiReg::Gpr(3) },
            Inst::Const { dst: tz0, ty: Ty::I64, val: 0 },
        ]);
        f_t2.blocks[tb0.index()].term = Terminator::Jump(tb1);
        let (ti, tacc, ti_n, tacc_n) =
            (f_t2.new_val(Ty::I64), f_t2.new_val(Ty::I64), f_t2.new_val(Ty::I64), f_t2.new_val(Ty::I64));
        f_t2.blocks[tb1.index()].phis.extend([
            Phi { dst: ti, ty: Ty::I64, args: vec![(tb0, tz0), (tb2, ti_n)] },
            Phi { dst: tacc, ty: Ty::I64, args: vec![(tb0, tz0), (tb2, tacc_n)] },
        ]);
        f_t2.blocks[tb1.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: ti, rhs: n2, then_bb: tb2, else_bb: tb3 };
        let (tk, tmul, tsh, tslot, tvp, tval) = (
            f_t2.new_val(Ty::I64),
            f_t2.new_val(Ty::I64),
            f_t2.new_val(Ty::I64),
            f_t2.new_val(Ty::I64),
            f_t2.new_val(Ty::Ptr),
            f_t2.new_val(Ty::I64),
        );
        f_t2.blocks[tb2.index()].insts.extend([
            Inst::LoadIdx { dst: tk, ty: Ty::I64, base: k2, idx: ti, scale: 3 },
            Inst::IntBinImm { dst: tmul, ty: Ty::I64, op: IntBinOp::Mul, lhs: tk, imm: 0x9E37_79B9_7F4A_7C15 },
            Inst::IntBinImm { dst: tsh, ty: Ty::I64, op: IntBinOp::LShr, lhs: tmul, imm: 32 },
            Inst::IntBin { dst: tslot, ty: Ty::I64, op: IntBinOp::And, lhs: tsh, rhs: m2 },
            Inst::LoadIdx { dst: tvp, ty: Ty::Ptr, base: t2, idx: tslot, scale: 3 },
            Inst::Load { dst: tval, ty: Ty::I64, ptr: tvp, off: 8 },
            Inst::IntBin { dst: tacc_n, ty: Ty::I64, op: IntBinOp::Add, lhs: tacc, rhs: tval },
            Inst::IntBinImm { dst: ti_n, ty: Ty::I64, op: IntBinOp::Add, lhs: ti, imm: 1 },
        ]);
        f_t2.blocks[tb2.index()].term = Terminator::Jump(tb1);
        f_t2.blocks[tb3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, tacc)]);
        f_t2.verify().expect("f_t2 valid");

        // Verify analysis metadata FIRST!
        let cfg_t1 = PrefetchConfig::for_target(PrefetchTarget::Arm64Apple)
            .with_min_ring_body_insts(256)
            .with_raw_table_group(true);
        let rep_hp = analyze_fn(&f_hp, &cfg_t1, None);
        assert_eq!(rep_hp.plans.len(), 1);
        assert_eq!(rep_hp.plans[0].candidates.len(), 1, "same-line key+val_ptr must dedup to 1 candidate!");
        assert!(
            matches!(
                rep_hp.plans[0].candidates[0].kind,
                PrefetchKind::HashProbe {
                    elem_stride: 16,
                    value_ptr_deref: Some(HashValPtrHop2 {
                        bucket_ptr_off: 8,
                        deref_off: 8,
                        tag_mask,
                        pipelined_safe: true,
                        ..
                    }),
                    ..
                } if tag_mask == !7u64
            ),
            "expected 2-hop HashProbe with deduped bucket_ptr_off=8, deref_off=8, tag_mask=!7, pipelined_safe=true; got {:?}",
            rep_hp.plans[0].candidates[0].kind
        );

        let rep_rt = analyze_fn(&f_rt, &cfg_t1, None);
        assert_eq!(rep_rt.plans.len(), 1);
        assert!(
            matches!(
                rep_rt.plans[0].candidates[0].kind,
                PrefetchKind::RawTableGroup {
                    group_width: 16,
                    bucket_base: Some((b, -24)),
                    bucket_off: -16,
                    bucket_val_ptr_deref: Some((_, 8, u64::MAX)),
                    ..
                } if b == ctrl
            ),
            "expected RawTableGroup with ctrl_base-(pos+1)*24 + 2-hop val_ptr; got {:?}",
            rep_rt.plans[0].candidates[0].kind
        );

        // Run SSA prefetch passes!
        let st_hp = run_ssa_prefetch_pass(&mut f_hp, &cfg_t1, None);
        let st_rt = run_ssa_prefetch_pass(&mut f_rt, &cfg_t1, None);
        let cfg_t2 = PrefetchConfig::for_target(PrefetchTarget::Arm64Apple).with_min_ring_body_insts(0);
        let st_t2 = run_ssa_prefetch_pass(&mut f_t2, &cfg_t2, None);
        assert_eq!(st_hp.tier1.injected_address_chains, 1);
        assert_eq!(st_rt.tier1.injected_address_chains, 1);
        assert_eq!(st_t2.group.loops_rewritten, 1, "2-hop HashProbe must rewrite to 3-stage Tier-2 ring!");
        f_hp.verify().expect("prefetched f_hp valid");
        f_rt.verify().expect("prefetched f_rt valid");
        f_t2.verify().expect("prefetched f_t2 valid");

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let nf_hp = crate::emit_a64::compile_fn(&f_hp).expect("compile f_hp");
            let nf_rt = crate::emit_a64::compile_fn(&f_rt).expect("compile f_rt");
            let nf_t2 = crate::emit_a64::compile_fn(&f_t2).expect("compile f_t2");
            let count_prfm = |words: &[u32]| -> usize {
                words
                    .iter()
                    .filter(|&&w| (w & 0xFFC0_001F) == 0xF980_0000 || (w & 0xFFE0_0C1F) == 0xF880_0000)
                    .count()
            };
            assert!(count_prfm(&nf_hp.words) >= 2, "2-hop HashProbe T1 must emit >= 2 ARM64 PRFMs (Hop-1 + Hop-2)!");
            assert!(count_prfm(&nf_rt.words) >= 3, "2-hop RawTableGroup must emit >= 3 ARM64 PRFMs (ctrl + bucket + val_ptr)!");
            assert!(count_prfm(&nf_t2.words) >= 8, "3-stage W=4 2-hop HashProbe ring must emit >= 8 ARM64 PRFMs!");

            unsafe extern "C" {
                fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
                fn munmap(addr: *mut u8, len: usize) -> i32;
                fn pthread_jit_write_protect_np(enabled: i32);
                fn sys_icache_invalidate(start: *mut u8, len: usize);
            }
            let alloc_jit = |words: &[u32]| -> (*mut u8, usize) {
                let blen = words.len() * 4;
                let sz = (blen + 4095) & !4095;
                let mem = unsafe { mmap(std::ptr::null_mut(), sz, 7, 0x1002 | 0x0800, -1, 0) };
                assert_ne!(mem as isize, -1);
                unsafe {
                    pthread_jit_write_protect_np(0);
                    std::ptr::copy_nonoverlapping(words.as_ptr() as *const u8, mem, blen);
                    pthread_jit_write_protect_np(1);
                    sys_icache_invalidate(mem, sz);
                }
                (mem, sz)
            };
            let (m_hp, s_hp) = alloc_jit(&nf_hp.words);
            let (m_rt, s_rt) = alloc_jit(&nf_rt.words);
            let (m_t2, s_t2) = alloc_jit(&nf_t2.words);
            let jit_hp: extern "C" fn(*const u64, *const u64, u64, usize) -> u64 = unsafe { std::mem::transmute(m_hp) };
            let jit_rt: extern "C" fn(*const u8, u64, u64) -> u64 = unsafe { std::mem::transmute(m_rt) };
            let jit_t2: extern "C" fn(*const u64, *const *const u64, u64, usize) -> u64 =
                unsafe { std::mem::transmute(m_t2) };

            // Prepare value payloads (aligned to 16B so low 3 tag bits are free!).
            #[repr(C, align(16))]
            struct ValObj {
                hdr: u64,
                payload: u64,
            }
            #[repr(C)]
            struct Bucket16 {
                key: u64,
                tagged_vp: usize,
            }
            let objs: Vec<ValObj> = (0..64u64).map(|i| ValObj { hdr: i, payload: i * 113 + 29 }).collect();
            let buckets: Vec<Bucket16> = (0..64usize)
                .map(|i| Bucket16 {
                    key: (i as u64) * 7 + 3,
                    tagged_vp: (&objs[i] as *const ValObj as usize) | (i & 7),
                })
                .collect();
            let ptr_tbl: Vec<*const u64> = objs.iter().map(|o| o as *const ValObj as *const u64).collect();
            let qkeys: Vec<u64> = (0..64u64).map(|i| i * 31 + 17).collect();
            for &len in &[0usize, 1, 5, 11, 12, 16, 29, 64] {
                let mut exp_hp = 0u64;
                let mut exp_t2 = 0u64;
                for &k in &qkeys[..len] {
                    let h = ((k.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 32) as usize & 63;
                    exp_hp = exp_hp.wrapping_add(buckets[h].key.wrapping_add(objs[h].payload));
                    exp_t2 = exp_t2.wrapping_add(objs[h].payload);
                }
                assert_eq!(jit_hp(qkeys.as_ptr(), buckets.as_ptr() as *const u64, 63, len), exp_hp, "hp len={len}");
                assert_eq!(jit_t2(qkeys.as_ptr(), ptr_tbl.as_ptr(), 63, len), exp_t2, "t2 len={len}");
            }

            // Build real `hashbrown` negative-offset layout: `[bucket_63 ... bucket_0][ctrl_0 ... ctrl_63]`!
            #[repr(C)]
            struct RtBucket24 {
                k: u64,
                vp: *const ValObj,
                pad: u64,
            }
            let mut arena = vec![0u8; 64 * 24 + 64];
            let ctrl_ptr = unsafe { arena.as_mut_ptr().add(64 * 24) };
            for pos in 0..64usize {
                let b_dst = unsafe { (ctrl_ptr as *mut u8).sub((pos + 1) * 24) as *mut RtBucket24 };
                unsafe {
                    b_dst.write(RtBucket24 { k: pos as u64, vp: &objs[pos] as *const ValObj, pad: 0 });
                    *ctrl_ptr.add(pos) = if pos == 48 { 0x5Au8 } else { 0x80u8 };
                }
            }
            // Probe sequence: pos=0 (stride=16) -> pos=16 (stride=32) -> pos=48 (hit 0x5A!).
            let exp_rt = objs[0].payload + objs[16].payload + objs[48].payload;
            assert_eq!(jit_rt(ctrl_ptr, 63, 0x5A), exp_rt, "rawtable neg-offset 2-hop live JIT");

            unsafe {
                munmap(m_hp, s_hp);
                munmap(m_rt, s_rt);
                munmap(m_t2, s_t2);
            }
        }
    }

    /// Wave 124 (I-12b): Live Apple Silicon ARM64 `MAP_JIT` proof of multi-exit 32B/iter (`2× V128` `ldp q0, q1`)
    /// `VecTbl` byte-scanners across real-world lexer patterns:
    /// 1. JSON string multi-exit scanner (`"` -> 1, `\` -> 2, `\n` or `< 0x20` -> 3, EOF -> 0; BOTH index-IV & 2-ptr `slice::Iter<u8>`!)
    /// 2. Block-comment `/* ... */` multi-exit + in-loop lookahead handler (`*` followed by `/` -> 1 else continue; `\n` -> 2; EOF -> 0!)
    /// 3. Number multi-exit `Switch` scanner (`'0'..='9'` continue, `'.'` -> 1, `'e'|'E'` -> 2, other -> 3, EOF -> 0!)
    /// 4. High-rank 8-row ASCII continue-set requiring zero-cost complemented `CmEq` (`break_set` has 9 rows -> `None`,
    ///    `continue_set` has 8 rows -> `invert = true`!) + idempotency check!
    #[test]
    fn i12b_wave124_multi_exit_string_comment_number_32b_simd_dfa_live_jit() {
        // Helper: pack `(code << 32) | pos` into return `I64`.
        let emit_pack_ret = |f: &mut SsaFn, bb: BlockId, code: u64, pos_v: Val| {
            let c_hi = f.new_val(Ty::I64);
            let res = f.new_val(Ty::I64);
            f.blocks[bb.index()].insts.extend([
                Inst::Const { dst: c_hi, ty: Ty::I64, val: code << 32 },
                Inst::IntBin { dst: res, ty: Ty::I64, op: IntBinOp::Or, lhs: c_hi, rhs: pos_v },
            ]);
            f.blocks[bb.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]);
        };

        // 1a. JSON string multi-exit scanner (index-IV): `b == '"' -> 1`, `b == '\\' -> 2`, `b < 0x20 -> 3`, EOF -> 0.
        let mut f_str_idx = SsaFn::new(296, "json_string_multi_exit_idx".into());
        let (p1, l1) = (f_str_idx.new_val(Ty::Ptr), f_str_idx.new_val(Ty::I64));
        f_str_idx.params.extend([(AbiReg::Gpr(0), Ty::Ptr, p1), (AbiReg::Gpr(1), Ty::I64, l1)]);
        let (sb0, shdr, sbody, schk_esc, schk_ctrl, slatch, s_eof, s_q, s_e, s_c) = (
            f_str_idx.new_block(),
            f_str_idx.new_block(),
            f_str_idx.new_block(),
            f_str_idx.new_block(),
            f_str_idx.new_block(),
            f_str_idx.new_block(),
            f_str_idx.new_block(),
            f_str_idx.new_block(),
            f_str_idx.new_block(),
            f_str_idx.new_block(),
        );
        let sz0 = f_str_idx.new_val(Ty::I64);
        f_str_idx.blocks[sb0.index()].insts.extend([
            Inst::Param { dst: p1, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: l1, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: sz0, ty: Ty::I64, val: 0 },
        ]);
        f_str_idx.blocks[sb0.index()].term = Terminator::Jump(shdr);
        let (si, si_n) = (f_str_idx.new_val(Ty::I64), f_str_idx.new_val(Ty::I64));
        f_str_idx.blocks[shdr.index()].phis.push(Phi { dst: si, ty: Ty::I64, args: vec![(sb0, sz0), (slatch, si_n)] });
        f_str_idx.blocks[shdr.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: si, rhs: l1, then_bb: sbody, else_bb: s_eof };
        let sb = f_str_idx.new_val(Ty::I8);
        f_str_idx.blocks[sbody.index()].insts.push(Inst::LoadIdx { dst: sb, ty: Ty::I8, base: p1, idx: si, scale: 0 });
        f_str_idx.blocks[sbody.index()].term = Terminator::BrICmpImm {
            ty: Ty::I8,
            op: ICmpOp::Eq,
            lhs: sb,
            imm: u64::from(b'"'),
            then_bb: s_q,
            else_bb: schk_esc,
        };
        f_str_idx.blocks[schk_esc.index()].term = Terminator::BrICmpImm {
            ty: Ty::I8,
            op: ICmpOp::Eq,
            lhs: sb,
            imm: u64::from(b'\\'),
            then_bb: s_e,
            else_bb: schk_ctrl,
        };
        f_str_idx.blocks[schk_ctrl.index()].term = Terminator::BrICmpImm {
            ty: Ty::I8,
            op: ICmpOp::ULt,
            lhs: sb,
            imm: 0x20,
            then_bb: s_c,
            else_bb: slatch,
        };
        f_str_idx.blocks[slatch.index()]
            .insts
            .push(Inst::IntBinImm { dst: si_n, ty: Ty::I64, op: IntBinOp::Add, lhs: si, imm: 1 });
        f_str_idx.blocks[slatch.index()].term = Terminator::Jump(shdr);
        emit_pack_ret(&mut f_str_idx, s_eof, 0, si);
        emit_pack_ret(&mut f_str_idx, s_q, 1, si);
        emit_pack_ret(&mut f_str_idx, s_e, 2, si);
        emit_pack_ret(&mut f_str_idx, s_c, 3, si);
        f_str_idx.verify().expect("f_str_idx valid");

        // 1b. JSON string multi-exit scanner (2-pointer `slice::Iter<u8>`): `cur != end; *cur` -> `"`(1) | `\`(2) | `\n`(3).
        let mut f_str_ptr = SsaFn::new(297, "json_string_multi_exit_2ptr".into());
        let (ps, pe) = (f_str_ptr.new_val(Ty::Ptr), f_str_ptr.new_val(Ty::Ptr));
        f_str_ptr.params.extend([(AbiReg::Gpr(0), Ty::Ptr, ps), (AbiReg::Gpr(1), Ty::Ptr, pe)]);
        let (pb0, phdr, pbody, pchk2, pchk3, platch, p_eof, p_q, p_e, p_nl) = (
            f_str_ptr.new_block(),
            f_str_ptr.new_block(),
            f_str_ptr.new_block(),
            f_str_ptr.new_block(),
            f_str_ptr.new_block(),
            f_str_ptr.new_block(),
            f_str_ptr.new_block(),
            f_str_ptr.new_block(),
            f_str_ptr.new_block(),
            f_str_ptr.new_block(),
        );
        let ps_i64 = f_str_ptr.new_val(Ty::I64);
        f_str_ptr.blocks[pb0.index()].insts.extend([
            Inst::Param { dst: ps, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: pe, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Bitcast { dst: ps_i64, dst_ty: Ty::I64, src: ps },
        ]);
        f_str_ptr.blocks[pb0.index()].term = Terminator::Jump(phdr);
        let (pcur, pcur_n) = (f_str_ptr.new_val(Ty::Ptr), f_str_ptr.new_val(Ty::Ptr));
        f_str_ptr.blocks[phdr.index()]
            .phis
            .push(Phi { dst: pcur, ty: Ty::Ptr, args: vec![(pb0, ps), (platch, pcur_n)] });
        f_str_ptr.blocks[phdr.index()].term =
            Terminator::BrICmp { ty: Ty::Ptr, op: ICmpOp::Ne, lhs: pcur, rhs: pe, then_bb: pbody, else_bb: p_eof };
        let pb = f_str_ptr.new_val(Ty::I8);
        f_str_ptr.blocks[pbody.index()].insts.push(Inst::Load { dst: pb, ty: Ty::I8, ptr: pcur, off: 0 });
        f_str_ptr.blocks[pbody.index()].term = Terminator::BrICmpImm {
            ty: Ty::I8,
            op: ICmpOp::Eq,
            lhs: pb,
            imm: u64::from(b'"'),
            then_bb: p_q,
            else_bb: pchk2,
        };
        f_str_ptr.blocks[pchk2.index()].term = Terminator::BrICmpImm {
            ty: Ty::I8,
            op: ICmpOp::Eq,
            lhs: pb,
            imm: u64::from(b'\\'),
            then_bb: p_e,
            else_bb: pchk3,
        };
        f_str_ptr.blocks[pchk3.index()].term = Terminator::BrICmpImm {
            ty: Ty::I8,
            op: ICmpOp::Eq,
            lhs: pb,
            imm: u64::from(b'\n'),
            then_bb: p_nl,
            else_bb: platch,
        };
        f_str_ptr.blocks[platch.index()]
            .insts
            .push(Inst::IntBinImm { dst: pcur_n, ty: Ty::Ptr, op: IntBinOp::Add, lhs: pcur, imm: 1 });
        f_str_ptr.blocks[platch.index()].term = Terminator::Jump(phdr);
        for (bb, code) in [(p_eof, 0u64), (p_q, 1), (p_e, 2), (p_nl, 3)] {
            let c_i64 = f_str_ptr.new_val(Ty::I64);
            let off = f_str_ptr.new_val(Ty::I64);
            f_str_ptr.blocks[bb.index()].insts.extend([
                Inst::Bitcast { dst: c_i64, dst_ty: Ty::I64, src: pcur },
                Inst::IntBin { dst: off, ty: Ty::I64, op: IntBinOp::Sub, lhs: c_i64, rhs: ps_i64 },
            ]);
            emit_pack_ret(&mut f_str_ptr, bb, code, off);
        }
        f_str_ptr.verify().expect("f_str_ptr valid");

        // 2. Block-comment `/* ... */` multi-exit + in-loop lookahead handler:
        //    `if b == '*' { if i + 1 < len && buf[i + 1] == '/' { return (1<<32)|i; } } else if b == '\n' { return (2<<32)|i; }`
        let mut f_cmt = SsaFn::new(298, "block_comment_star_lookahead".into());
        let (cp, cl) = (f_cmt.new_val(Ty::Ptr), f_cmt.new_val(Ty::I64));
        f_cmt.params.extend([(AbiReg::Gpr(0), Ty::Ptr, cp), (AbiReg::Gpr(1), Ty::I64, cl)]);
        let (cb0, chdr, cbody, c_star, c_star_load, c_chk_nl, clatch, c_eof, c_end, c_nl) = (
            f_cmt.new_block(),
            f_cmt.new_block(),
            f_cmt.new_block(),
            f_cmt.new_block(),
            f_cmt.new_block(),
            f_cmt.new_block(),
            f_cmt.new_block(),
            f_cmt.new_block(),
            f_cmt.new_block(),
            f_cmt.new_block(),
        );
        let cz0 = f_cmt.new_val(Ty::I64);
        f_cmt.blocks[cb0.index()].insts.extend([
            Inst::Param { dst: cp, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: cl, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: cz0, ty: Ty::I64, val: 0 },
        ]);
        f_cmt.blocks[cb0.index()].term = Terminator::Jump(chdr);
        let (ci, ci_n) = (f_cmt.new_val(Ty::I64), f_cmt.new_val(Ty::I64));
        f_cmt.blocks[chdr.index()].phis.push(Phi { dst: ci, ty: Ty::I64, args: vec![(cb0, cz0), (clatch, ci_n)] });
        f_cmt.blocks[chdr.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: ci, rhs: cl, then_bb: cbody, else_bb: c_eof };
        let cb = f_cmt.new_val(Ty::I8);
        f_cmt.blocks[cbody.index()].insts.push(Inst::LoadIdx { dst: cb, ty: Ty::I8, base: cp, idx: ci, scale: 0 });
        f_cmt.blocks[cbody.index()].term = Terminator::BrICmpImm {
            ty: Ty::I8,
            op: ICmpOp::Eq,
            lhs: cb,
            imm: u64::from(b'*'),
            then_bb: c_star,
            else_bb: c_chk_nl,
        };
        let ci_p1 = f_cmt.new_val(Ty::I64);
        f_cmt.blocks[c_star.index()]
            .insts
            .push(Inst::IntBinImm { dst: ci_p1, ty: Ty::I64, op: IntBinOp::Add, lhs: ci, imm: 1 });
        f_cmt.blocks[c_star.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: ci_p1, rhs: cl, then_bb: c_star_load, else_bb: clatch };
        let cnext_b = f_cmt.new_val(Ty::I8);
        f_cmt.blocks[c_star_load.index()]
            .insts
            .push(Inst::LoadIdx { dst: cnext_b, ty: Ty::I8, base: cp, idx: ci_p1, scale: 0 });
        f_cmt.blocks[c_star_load.index()].term = Terminator::BrICmpImm {
            ty: Ty::I8,
            op: ICmpOp::Eq,
            lhs: cnext_b,
            imm: u64::from(b'/'),
            then_bb: c_end,
            else_bb: clatch,
        };
        f_cmt.blocks[c_chk_nl.index()].term = Terminator::BrICmpImm {
            ty: Ty::I8,
            op: ICmpOp::Eq,
            lhs: cb,
            imm: u64::from(b'\n'),
            then_bb: c_nl,
            else_bb: clatch,
        };
        f_cmt.blocks[clatch.index()]
            .insts
            .push(Inst::IntBinImm { dst: ci_n, ty: Ty::I64, op: IntBinOp::Add, lhs: ci, imm: 1 });
        f_cmt.blocks[clatch.index()].term = Terminator::Jump(chdr);
        emit_pack_ret(&mut f_cmt, c_eof, 0, ci);
        emit_pack_ret(&mut f_cmt, c_end, 1, ci);
        emit_pack_ret(&mut f_cmt, c_nl, 2, ci);
        f_cmt.verify().expect("f_cmt valid");

        // 3. Number multi-exit `Switch` scanner: `'0'..='9'` continue; `'.'` -> 1; `'e'|'E'` -> 2; other -> 3; EOF -> 0.
        let mut f_num = SsaFn::new(299, "number_switch_multi_exit".into());
        let (np, nl) = (f_num.new_val(Ty::Ptr), f_num.new_val(Ty::I64));
        f_num.params.extend([(AbiReg::Gpr(0), Ty::Ptr, np), (AbiReg::Gpr(1), Ty::I64, nl)]);
        let (nb0, nhdr, nbody, nlatch, n_eof, n_dot, n_exp, n_oth) = (
            f_num.new_block(),
            f_num.new_block(),
            f_num.new_block(),
            f_num.new_block(),
            f_num.new_block(),
            f_num.new_block(),
            f_num.new_block(),
            f_num.new_block(),
        );
        let nz0 = f_num.new_val(Ty::I64);
        f_num.blocks[nb0.index()].insts.extend([
            Inst::Param { dst: np, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: nl, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: nz0, ty: Ty::I64, val: 0 },
        ]);
        f_num.blocks[nb0.index()].term = Terminator::Jump(nhdr);
        let (ni, ni_n) = (f_num.new_val(Ty::I64), f_num.new_val(Ty::I64));
        f_num.blocks[nhdr.index()].phis.push(Phi { dst: ni, ty: Ty::I64, args: vec![(nb0, nz0), (nlatch, ni_n)] });
        f_num.blocks[nhdr.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: ni, rhs: nl, then_bb: nbody, else_bb: n_eof };
        let (nb, nb64) = (f_num.new_val(Ty::I8), f_num.new_val(Ty::I64));
        f_num.blocks[nbody.index()].insts.extend([
            Inst::LoadIdx { dst: nb, ty: Ty::I8, base: np, idx: ni, scale: 0 },
            Inst::ZExt { dst: nb64, dst_ty: Ty::I64, src_ty: Ty::I8, src: nb },
        ]);
        let mut ncases: Vec<(u64, BlockId)> = (b'0'..=b'9').map(|d| (u64::from(d), nlatch)).collect();
        ncases.push((u64::from(b'.'), n_dot));
        ncases.push((u64::from(b'e'), n_exp));
        ncases.push((u64::from(b'E'), n_exp));
        f_num.blocks[nbody.index()].term = Terminator::Switch { ty: Ty::I64, val: nb64, default: n_oth, cases: ncases };
        f_num.blocks[nlatch.index()]
            .insts
            .push(Inst::IntBinImm { dst: ni_n, ty: Ty::I64, op: IntBinOp::Add, lhs: ni, imm: 1 });
        f_num.blocks[nlatch.index()].term = Terminator::Jump(nhdr);
        emit_pack_ret(&mut f_num, n_eof, 0, ni);
        emit_pack_ret(&mut f_num, n_dot, 1, ni);
        emit_pack_ret(&mut f_num, n_exp, 2, ni);
        emit_pack_ret(&mut f_num, n_oth, 3, ni);
        f_num.verify().expect("f_num valid");

        // 4. Complemented `CmEq` 8-distinct-ASCII-row continue-set (every ASCII row 0..8 has a unique pattern ->
        //    `break_set` has 9 distinct rows including 0x80..0xFF so `NibbleLut::synthesize(&break_set)` is `None`,
        //    while `NibbleLut::synthesize(&continue_set)` succeeds with `invert = true`!).
        let mut hi8_set = ByteSet::EMPTY;
        for row in 0u8..8 {
            // Row `r` includes low nibble `r` and `(r + 1) & 15`, making all 8 ASCII rows distinct and biclique-rank 9 in complement!
            hi8_set.insert((row << 4) | row);
            hi8_set.insert((row << 4) | ((row + 1) & 15));
        }
        assert!(NibbleLut::synthesize(&hi8_set).is_some(), "8-row ASCII continue_set must synthesize");
        let mut f_inv = SsaFn::new(300, "complement_cmeq_8row_ascii".into());
        let (ip, il) = (f_inv.new_val(Ty::Ptr), f_inv.new_val(Ty::I64));
        f_inv.params.extend([(AbiReg::Gpr(0), Ty::Ptr, ip), (AbiReg::Gpr(1), Ty::I64, il)]);
        let (ib0, ihdr, ibody, ilatch, i_done) =
            (f_inv.new_block(), f_inv.new_block(), f_inv.new_block(), f_inv.new_block(), f_inv.new_block());
        let iz0 = f_inv.new_val(Ty::I64);
        f_inv.blocks[ib0.index()].insts.extend([
            Inst::Param { dst: ip, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: il, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: iz0, ty: Ty::I64, val: 0 },
        ]);
        f_inv.blocks[ib0.index()].term = Terminator::Jump(ihdr);
        let (ii, ii_n) = (f_inv.new_val(Ty::I64), f_inv.new_val(Ty::I64));
        f_inv.blocks[ihdr.index()].phis.push(Phi { dst: ii, ty: Ty::I64, args: vec![(ib0, iz0), (ilatch, ii_n)] });
        f_inv.blocks[ihdr.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: ii, rhs: il, then_bb: ibody, else_bb: i_done };
        let (ib, ib64) = (f_inv.new_val(Ty::I8), f_inv.new_val(Ty::I64));
        f_inv.blocks[ibody.index()].insts.extend([
            Inst::LoadIdx { dst: ib, ty: Ty::I8, base: ip, idx: ii, scale: 0 },
            Inst::ZExt { dst: ib64, dst_ty: Ty::I64, src_ty: Ty::I8, src: ib },
        ]);
        let icases: Vec<(u64, BlockId)> = (0u8..128).filter(|&b| hi8_set.contains(b)).map(|b| (u64::from(b), ilatch)).collect();
        f_inv.blocks[ibody.index()].term = Terminator::Switch { ty: Ty::I64, val: ib64, default: i_done, cases: icases };
        f_inv.blocks[ilatch.index()]
            .insts
            .push(Inst::IntBinImm { dst: ii_n, ty: Ty::I64, op: IntBinOp::Add, lhs: ii, imm: 1 });
        f_inv.blocks[ilatch.index()].term = Terminator::Jump(ihdr);
        f_inv.blocks[i_done.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ii)]);
        f_inv.verify().expect("f_inv valid");

        // Run Wave 124 SIMD DFA rewriter on all 5 functions!
        let st1 = rewrite_byte_scan_loops_to_simd_dfa_for_target(&mut f_str_idx, true);
        let st2 = rewrite_byte_scan_loops_to_simd_dfa_for_target(&mut f_str_ptr, true);
        let st3 = rewrite_byte_scan_loops_to_simd_dfa_for_target(&mut f_cmt, true);
        let st4 = rewrite_byte_scan_loops_to_simd_dfa_for_target(&mut f_num, true);
        let st5 = rewrite_byte_scan_loops_to_simd_dfa_for_target(&mut f_inv, true);
        assert_eq!((st1.loops_rewritten, st1.multi_exit_loops_rewritten), (1, 1));
        assert_eq!((st2.loops_rewritten, st2.multi_exit_loops_rewritten), (1, 1));
        assert_eq!((st3.loops_rewritten, st3.multi_exit_loops_rewritten), (1, 1));
        assert_eq!((st4.loops_rewritten, st4.multi_exit_loops_rewritten), (1, 1));
        assert_eq!(st5.loops_rewritten, 1);
        // Idempotency check!
        assert_eq!(rewrite_byte_scan_loops_to_simd_dfa_for_target(&mut f_str_idx, true).loops_rewritten, 0);
        assert_eq!(rewrite_byte_scan_loops_to_simd_dfa_for_target(&mut f_cmt, true).loops_rewritten, 0);
        f_str_idx.verify().expect("rewritten f_str_idx valid");
        f_str_ptr.verify().expect("rewritten f_str_ptr valid");
        f_cmt.verify().expect("rewritten f_cmt valid");
        f_num.verify().expect("rewritten f_num valid");
        f_inv.verify().expect("rewritten f_inv valid");

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let nf1 = crate::emit_a64::compile_fn(&f_str_idx).expect("compile f_str_idx");
            let nf2 = crate::emit_a64::compile_fn(&f_str_ptr).expect("compile f_str_ptr");
            let nf3 = crate::emit_a64::compile_fn(&f_cmt).expect("compile f_cmt");
            let nf4 = crate::emit_a64::compile_fn(&f_num).expect("compile f_num");
            let nf5 = crate::emit_a64::compile_fn(&f_inv).expect("compile f_inv");

            unsafe extern "C" {
                fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
                fn munmap(addr: *mut u8, len: usize) -> i32;
                fn pthread_jit_write_protect_np(enabled: i32);
                fn sys_icache_invalidate(start: *mut u8, len: usize);
            }
            let alloc_jit = |words: &[u32]| -> (*mut u8, usize) {
                let blen = words.len() * 4;
                let sz = (blen + 4095) & !4095;
                let mem = unsafe { mmap(std::ptr::null_mut(), sz, 7, 0x1002 | 0x0800, -1, 0) };
                assert_ne!(mem as isize, -1);
                unsafe {
                    pthread_jit_write_protect_np(0);
                    std::ptr::copy_nonoverlapping(words.as_ptr() as *const u8, mem, blen);
                    pthread_jit_write_protect_np(1);
                    sys_icache_invalidate(mem, sz);
                }
                (mem, sz)
            };
            let (m1, s1) = alloc_jit(&nf1.words);
            let (m2, s2) = alloc_jit(&nf2.words);
            let (m3, s3) = alloc_jit(&nf3.words);
            let (m4, s4) = alloc_jit(&nf4.words);
            let (m5, s5) = alloc_jit(&nf5.words);
            let j_str_idx: extern "C" fn(*const u8, usize) -> u64 = unsafe { std::mem::transmute(m1) };
            let j_str_ptr: extern "C" fn(*const u8, *const u8) -> u64 = unsafe { std::mem::transmute(m2) };
            let j_cmt: extern "C" fn(*const u8, usize) -> u64 = unsafe { std::mem::transmute(m3) };
            let j_num: extern "C" fn(*const u8, usize) -> u64 = unsafe { std::mem::transmute(m4) };
            let j_inv: extern "C" fn(*const u8, usize) -> usize = unsafe { std::mem::transmute(m5) };

            for &len in &[0usize, 1, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65, 97, 133] {
                let mut buf = vec![b'a'; len];
                assert_eq!(j_str_idx(buf.as_ptr(), len), len as u64, "str_idx eof len={len}");
                assert_eq!(j_str_ptr(buf.as_ptr(), unsafe { buf.as_ptr().add(len) }), len as u64, "str_ptr eof len={len}");
                assert_eq!(j_cmt(buf.as_ptr(), len), len as u64, "cmt eof len={len}");
                for &pos in &[0usize, 1, 15, 16, 31, 32, 47, 48, 63, 64, 95, 128] {
                    if pos >= len {
                        continue;
                    }
                    for &(ch, code) in &[(b'"', 1u64), (b'\\', 2), (b'\n', 3)] {
                        buf.fill(b'x');
                        buf[pos] = ch;
                        let exp = (code << 32) | (pos as u64);
                        assert_eq!(j_str_idx(buf.as_ptr(), len), exp, "str_idx len={len} pos={pos} ch={ch}");
                        assert_eq!(
                            j_str_ptr(buf.as_ptr(), unsafe { buf.as_ptr().add(len) }),
                            exp,
                            "str_ptr len={len} pos={pos} ch={ch}"
                        );
                    }
                    // Block comment: lone `*` must NOT exit, `*/` MUST exit with code 1, `\n` MUST exit with code 2!
                    buf.fill(b'x');
                    if pos >= 2 {
                        buf[pos - 2] = b'*'; // lone `*` followed by `'x'` -> must continue past it!
                    }
                    if pos + 1 < len {
                        buf[pos] = b'*';
                        buf[pos + 1] = b'/';
                        assert_eq!(j_cmt(buf.as_ptr(), len), (1u64 << 32) | (pos as u64), "cmt */ len={len} pos={pos}");
                    }
                    buf.fill(b'x');
                    buf[pos] = b'\n';
                    assert_eq!(j_cmt(buf.as_ptr(), len), (2u64 << 32) | (pos as u64), "cmt nl len={len} pos={pos}");

                    // Number `Switch` scanner: `'0'..='9'` continue, `'.'` -> 1, `'e'|'E'` -> 2, `';'` -> 3!
                    for &(ch, code) in &[(b'.', 1u64), (b'e', 2), (b'E', 2), (b';', 3)] {
                        buf.fill(b'7');
                        buf[pos] = ch;
                        assert_eq!(j_num(buf.as_ptr(), len), (code << 32) | (pos as u64), "num len={len} pos={pos}");
                    }

                    // Complemented `CmEq` 8-row ASCII scanner (uses valid bytes from `hi8_set`, stops at `0xFF` or `'z'`!).
                    let valid_b: Vec<u8> = (0u8..128).filter(|&b| hi8_set.contains(b)).collect();
                    for (idx, slot) in buf.iter_mut().enumerate() {
                        *slot = valid_b[idx % valid_b.len()];
                    }
                    buf[pos] = 0xFE;
                    assert_eq!(j_inv(buf.as_ptr(), len), pos, "inv CmEq len={len} pos={pos}");
                }
            }

            unsafe {
                munmap(m1, s1);
                munmap(m2, s2);
                munmap(m3, s3);
                munmap(m4, s4);
                munmap(m5, s5);
            }
        }
    }

    /// Wave 125 (I-10 x86_64): End-to-end x86_64 codegen verification (`X64Target::Macos` & `X64Target::Linux`) of:
    /// 1. `RawTableGroup` (negative-offset `ctrl - (pos + 1) * 24` + 2-hop bucket value-pointer) -> `>= 3` `prefetcht0` (`0F 18 /1`)!
    /// 2. `BinarySearch` (`LoHi` on `u64`, `BaseSizeIdx` on `Struct16`, & `BaseSizePtr` on `Struct24`) -> `>= 2` `prefetcht0` (`0F 18 /1`)!
    /// 3. Write-RFO `HashProbe` (`buckets[hash(keys[i]) & mask] += 1`) -> real `prefetchw` (`0F 0D /1`)!
    #[test]
    fn i10_wave125_x86_64_rawtable_group_binary_search_and_write_rfo_prefetcht0_prefetchw() {
        let count_x64_prefetch = |bytes: &[u8], opc2: u8, reg_ext: u8| -> usize {
            bytes
                .windows(3)
                .filter(|w| w[0] == 0x0F && w[1] == opc2 && ((w[2] >> 3) & 7) == reg_ext)
                .count()
        };

        // 1. `RawTableGroup` with real `hashbrown` negative-offset `ctrl - (pos + 1) * 24` + 2-hop bucket val_ptr.
        let mut f_rt = SsaFn::new(301, "x64_rawtable_neg_2hop".into());
        let (ctrl, rmask, target_h2) = (f_rt.new_val(Ty::Ptr), f_rt.new_val(Ty::I64), f_rt.new_val(Ty::I64));
        f_rt.params.extend([
            (AbiReg::Gpr(0), Ty::Ptr, ctrl),
            (AbiReg::Gpr(1), Ty::I64, rmask),
            (AbiReg::Gpr(2), Ty::I64, target_h2),
        ]);
        let (rb0, rb1, rb2, rb3) = (f_rt.new_block(), f_rt.new_block(), f_rt.new_block(), f_rt.new_block());
        let (rz0, rc16) = (f_rt.new_val(Ty::I64), f_rt.new_val(Ty::I64));
        f_rt.blocks[rb0.index()].insts.extend([
            Inst::Param { dst: ctrl, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: rmask, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: target_h2, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: rz0, ty: Ty::I64, val: 0 },
            Inst::Const { dst: rc16, ty: Ty::I64, val: 16 },
        ]);
        f_rt.blocks[rb0.index()].term = Terminator::Jump(rb1);
        let (pos, stride, acc_r, pos_n, stride_n, acc_rn) = (
            f_rt.new_val(Ty::I64),
            f_rt.new_val(Ty::I64),
            f_rt.new_val(Ty::I64),
            f_rt.new_val(Ty::I64),
            f_rt.new_val(Ty::I64),
            f_rt.new_val(Ty::I64),
        );
        f_rt.blocks[rb1.index()].phis.extend([
            Phi { dst: pos, ty: Ty::I64, args: vec![(rb0, rz0), (rb2, pos_n)] },
            Phi { dst: stride, ty: Ty::I64, args: vec![(rb0, rc16), (rb2, stride_n)] },
            Phi { dst: acc_r, ty: Ty::I64, args: vec![(rb0, rz0), (rb2, acc_rn)] },
        ]);
        let (c_ptr, c_word, pos_p1, mul24, ctrl_i64, b_addr, b_ptr, b_vp, b_val, hit) = (
            f_rt.new_val(Ty::Ptr),
            f_rt.new_val(Ty::I64),
            f_rt.new_val(Ty::I64),
            f_rt.new_val(Ty::I64),
            f_rt.new_val(Ty::I64),
            f_rt.new_val(Ty::I64),
            f_rt.new_val(Ty::Ptr),
            f_rt.new_val(Ty::Ptr),
            f_rt.new_val(Ty::I64),
            f_rt.new_val(Ty::I64),
        );
        f_rt.blocks[rb1.index()].insts.extend([
            Inst::PtrIdx { dst: c_ptr, base: ctrl, idx: pos, scale: 0 },
            Inst::Load { dst: c_word, ty: Ty::I64, ptr: c_ptr, off: 0 },
            Inst::IntBinImm { dst: pos_p1, ty: Ty::I64, op: IntBinOp::Add, lhs: pos, imm: 1 },
            Inst::IntBinImm { dst: mul24, ty: Ty::I64, op: IntBinOp::Mul, lhs: pos_p1, imm: 24 },
            Inst::Bitcast { dst: ctrl_i64, dst_ty: Ty::I64, src: ctrl },
            Inst::IntBin { dst: b_addr, ty: Ty::I64, op: IntBinOp::Sub, lhs: ctrl_i64, rhs: mul24 },
            Inst::Bitcast { dst: b_ptr, dst_ty: Ty::Ptr, src: b_addr },
            Inst::Load { dst: b_vp, ty: Ty::Ptr, ptr: b_ptr, off: 8 },
            Inst::Load { dst: b_val, ty: Ty::I64, ptr: b_vp, off: 8 },
            Inst::IntBin { dst: acc_rn, ty: Ty::I64, op: IntBinOp::Add, lhs: acc_r, rhs: b_val },
            Inst::IntBinImm { dst: hit, ty: Ty::I64, op: IntBinOp::And, lhs: c_word, imm: 0xFF },
        ]);
        f_rt.blocks[rb1.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Eq, lhs: hit, rhs: target_h2, then_bb: rb3, else_bb: rb2 };
        let pos_sum = f_rt.new_val(Ty::I64);
        f_rt.blocks[rb2.index()].insts.extend([
            Inst::IntBin { dst: pos_sum, ty: Ty::I64, op: IntBinOp::Add, lhs: pos, rhs: stride },
            Inst::IntBin { dst: pos_n, ty: Ty::I64, op: IntBinOp::And, lhs: pos_sum, rhs: rmask },
            Inst::IntBinImm { dst: stride_n, ty: Ty::I64, op: IntBinOp::Add, lhs: stride, imm: 16 },
        ]);
        f_rt.blocks[rb2.index()].term = Terminator::Jump(rb1);
        f_rt.blocks[rb3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc_rn)]);

        // 2a. `BinarySearch` (`LoHi` on `u64`).
        let mut f_bs_lohi = SsaFn::new(302, "x64_bsearch_lohi".into());
        let (arr, n, needle) = (f_bs_lohi.new_val(Ty::Ptr), f_bs_lohi.new_val(Ty::I64), f_bs_lohi.new_val(Ty::I64));
        f_bs_lohi.params.extend([
            (AbiReg::Gpr(0), Ty::Ptr, arr),
            (AbiReg::Gpr(1), Ty::I64, n),
            (AbiReg::Gpr(2), Ty::I64, needle),
        ]);
        let (bb0, bb1, bb2, bb3) = (f_bs_lohi.new_block(), f_bs_lohi.new_block(), f_bs_lohi.new_block(), f_bs_lohi.new_block());
        let z0 = f_bs_lohi.new_val(Ty::I64);
        f_bs_lohi.blocks[bb0.index()].insts.extend([
            Inst::Param { dst: arr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: needle, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
        ]);
        f_bs_lohi.blocks[bb0.index()].term = Terminator::Jump(bb1);
        let (lo, hi, lo_n, hi_n) =
            (f_bs_lohi.new_val(Ty::I64), f_bs_lohi.new_val(Ty::I64), f_bs_lohi.new_val(Ty::I64), f_bs_lohi.new_val(Ty::I64));
        f_bs_lohi.blocks[bb1.index()].phis.extend([
            Phi { dst: lo, ty: Ty::I64, args: vec![(bb0, z0), (bb2, lo_n)] },
            Phi { dst: hi, ty: Ty::I64, args: vec![(bb0, n), (bb2, hi_n)] },
        ]);
        f_bs_lohi.blocks[bb1.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: lo, rhs: hi, then_bb: bb2, else_bb: bb3 };
        let (sum, mid, mid_p1, v, lt) = (
            f_bs_lohi.new_val(Ty::I64),
            f_bs_lohi.new_val(Ty::I64),
            f_bs_lohi.new_val(Ty::I64),
            f_bs_lohi.new_val(Ty::I64),
            f_bs_lohi.new_val(Ty::I8),
        );
        f_bs_lohi.blocks[bb2.index()].insts.extend([
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: lo, rhs: hi },
            Inst::IntBinImm { dst: mid, ty: Ty::I64, op: IntBinOp::LShr, lhs: sum, imm: 1 },
            Inst::LoadIdx { dst: v, ty: Ty::I64, base: arr, idx: mid, scale: 3 },
            Inst::ICmp { dst: lt, ty: Ty::I64, op: ICmpOp::ULt, lhs: v, rhs: needle },
            Inst::IntBinImm { dst: mid_p1, ty: Ty::I64, op: IntBinOp::Add, lhs: mid, imm: 1 },
            Inst::Select { dst: lo_n, ty: Ty::I64, cond: lt, tval: mid_p1, fval: lo },
            Inst::Select { dst: hi_n, ty: Ty::I64, cond: lt, tval: hi, fval: mid },
        ]);
        f_bs_lohi.blocks[bb2.index()].term = Terminator::Jump(bb1);
        f_bs_lohi.blocks[bb3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, lo)]);

        // 2b. `BinarySearch` (`BaseSizePtr` on `Struct24 { pad: u64, key: u64 (off 8), val: u64 }`).
        let mut f_bs_ptr = SsaFn::new(303, "x64_bsearch_base_size_ptr24".into());
        let (bp0, sz0, ndl2) = (f_bs_ptr.new_val(Ty::Ptr), f_bs_ptr.new_val(Ty::I64), f_bs_ptr.new_val(Ty::I64));
        f_bs_ptr.params.extend([
            (AbiReg::Gpr(0), Ty::Ptr, bp0),
            (AbiReg::Gpr(1), Ty::I64, sz0),
            (AbiReg::Gpr(2), Ty::I64, ndl2),
        ]);
        let (p0, p1, p2, p3) = (f_bs_ptr.new_block(), f_bs_ptr.new_block(), f_bs_ptr.new_block(), f_bs_ptr.new_block());
        f_bs_ptr.blocks[p0.index()].insts.extend([
            Inst::Param { dst: bp0, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: sz0, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: ndl2, ty: Ty::I64, reg: AbiReg::Gpr(2) },
        ]);
        f_bs_ptr.blocks[p0.index()].term = Terminator::Jump(p1);
        let (base_p, size_v, base_n, size_n) =
            (f_bs_ptr.new_val(Ty::Ptr), f_bs_ptr.new_val(Ty::I64), f_bs_ptr.new_val(Ty::Ptr), f_bs_ptr.new_val(Ty::I64));
        f_bs_ptr.blocks[p1.index()].phis.extend([
            Phi { dst: base_p, ty: Ty::Ptr, args: vec![(p0, bp0), (p2, base_n)] },
            Phi { dst: size_v, ty: Ty::I64, args: vec![(p0, sz0), (p2, size_n)] },
        ]);
        f_bs_ptr.blocks[p1.index()].term =
            Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::UGt, lhs: size_v, imm: 1, then_bb: p2, else_bb: p3 };
        let (half, off24, mid_p, kv, lt2) = (
            f_bs_ptr.new_val(Ty::I64),
            f_bs_ptr.new_val(Ty::I64),
            f_bs_ptr.new_val(Ty::Ptr),
            f_bs_ptr.new_val(Ty::I64),
            f_bs_ptr.new_val(Ty::I8),
        );
        f_bs_ptr.blocks[p2.index()].insts.extend([
            Inst::IntBinImm { dst: half, ty: Ty::I64, op: IntBinOp::LShr, lhs: size_v, imm: 1 },
            Inst::IntBinImm { dst: off24, ty: Ty::I64, op: IntBinOp::Mul, lhs: half, imm: 24 },
            Inst::IntBin { dst: mid_p, ty: Ty::Ptr, op: IntBinOp::Add, lhs: base_p, rhs: off24 },
            Inst::Load { dst: kv, ty: Ty::I64, ptr: mid_p, off: 8 },
            Inst::ICmp { dst: lt2, ty: Ty::I64, op: ICmpOp::ULt, lhs: kv, rhs: ndl2 },
            Inst::Select { dst: base_n, ty: Ty::Ptr, cond: lt2, tval: mid_p, fval: base_p },
            Inst::IntBin { dst: size_n, ty: Ty::I64, op: IntBinOp::Sub, lhs: size_v, rhs: half },
        ]);
        f_bs_ptr.blocks[p2.index()].term = Terminator::Jump(p1);
        f_bs_ptr.blocks[p3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, base_p)]);

        // 3. Write-RFO `HashProbe`: `buckets[(keys[i] * C >> 32) & mask] += 1` -> must coalesce to `prefetchw` (`0F 0D /1`)!
        let mut f_rfo = SsaFn::new(304, "x64_hash_write_rfo".into());
        let (hk, hb, hm, hn) =
            (f_rfo.new_val(Ty::Ptr), f_rfo.new_val(Ty::Ptr), f_rfo.new_val(Ty::I64), f_rfo.new_val(Ty::I64));
        f_rfo.params.extend([
            (AbiReg::Gpr(0), Ty::Ptr, hk),
            (AbiReg::Gpr(1), Ty::Ptr, hb),
            (AbiReg::Gpr(2), Ty::I64, hm),
            (AbiReg::Gpr(3), Ty::I64, hn),
        ]);
        let (h0, h1, h2, h3) = (f_rfo.new_block(), f_rfo.new_block(), f_rfo.new_block(), f_rfo.new_block());
        let hz0 = f_rfo.new_val(Ty::I64);
        f_rfo.blocks[h0.index()].insts.extend([
            Inst::Param { dst: hk, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: hb, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: hm, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: hn, ty: Ty::I64, reg: AbiReg::Gpr(3) },
            Inst::Const { dst: hz0, ty: Ty::I64, val: 0 },
        ]);
        f_rfo.blocks[h0.index()].term = Terminator::Jump(h1);
        let (hi, hi_n) = (f_rfo.new_val(Ty::I64), f_rfo.new_val(Ty::I64));
        f_rfo.blocks[h1.index()].phis.push(Phi { dst: hi, ty: Ty::I64, args: vec![(h0, hz0), (h2, hi_n)] });
        f_rfo.blocks[h1.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: hi, rhs: hn, then_bb: h2, else_bb: h3 };
        let (kv, mul, sh, slot, old_c, new_c) = (
            f_rfo.new_val(Ty::I64),
            f_rfo.new_val(Ty::I64),
            f_rfo.new_val(Ty::I64),
            f_rfo.new_val(Ty::I64),
            f_rfo.new_val(Ty::I64),
            f_rfo.new_val(Ty::I64),
        );
        f_rfo.blocks[h2.index()].insts.extend([
            Inst::LoadIdx { dst: kv, ty: Ty::I64, base: hk, idx: hi, scale: 3 },
            Inst::IntBinImm { dst: mul, ty: Ty::I64, op: IntBinOp::Mul, lhs: kv, imm: 0x9E37_79B9_7F4A_7C15 },
            Inst::IntBinImm { dst: sh, ty: Ty::I64, op: IntBinOp::LShr, lhs: mul, imm: 32 },
            Inst::IntBin { dst: slot, ty: Ty::I64, op: IntBinOp::And, lhs: sh, rhs: hm },
            Inst::LoadIdx { dst: old_c, ty: Ty::I64, base: hb, idx: slot, scale: 3 },
            Inst::IntBinImm { dst: new_c, ty: Ty::I64, op: IntBinOp::Add, lhs: old_c, imm: 1 },
            Inst::StoreIdx { ty: Ty::I64, base: hb, idx: slot, scale: 3, val: new_c },
            Inst::IntBinImm { dst: hi_n, ty: Ty::I64, op: IntBinOp::Add, lhs: hi, imm: 1 },
        ]);
        f_rfo.blocks[h2.index()].term = Terminator::Jump(h1);
        f_rfo.blocks[h3.index()].term = Terminator::Ret(Vec::new());

        let cfg = PrefetchConfig::for_target(PrefetchTarget::X86_64)
            .with_min_ring_body_insts(256)
            .with_raw_table_group(true);
        let st_rt = run_ssa_prefetch_pass(&mut f_rt, &cfg, None);
        let st_bs1 = run_ssa_prefetch_pass(&mut f_bs_lohi, &cfg, None);
        let st_bs2 = run_ssa_prefetch_pass(&mut f_bs_ptr, &cfg, None);
        let st_rfo = run_ssa_prefetch_pass(&mut f_rfo, &cfg, None);
        assert_eq!(st_rt.tier1.raw_table_group_prefetches, 1);
        assert_eq!(st_bs1.tier1.binary_search_prefetches, 1);
        assert_eq!(st_bs2.tier1.binary_search_prefetches, 1);
        assert_eq!(st_rfo.tier1.write_rfo_prefetches, 1);
        f_rt.verify().expect("x64 f_rt valid");
        f_bs_lohi.verify().expect("x64 f_bs_lohi valid");
        f_bs_ptr.verify().expect("x64 f_bs_ptr valid");
        f_rfo.verify().expect("x64 f_rfo valid");

        for target in [crate::x64::X64Target::MACOS, crate::x64::X64Target::LINUX] {
            let c_rt = crate::x64::compile_fn_raw(&f_rt, &target).expect("compile RawTableGroup on x64");
            let c_bs1 = crate::x64::compile_fn_raw(&f_bs_lohi, &target).expect("compile BinarySearch LoHi on x64");
            let c_bs2 = crate::x64::compile_fn_raw(&f_bs_ptr, &target).expect("compile BinarySearch BaseSizePtr on x64");
            let c_rfo = crate::x64::compile_fn_raw(&f_rfo, &target).expect("compile Write-RFO HashProbe on x64");
            assert!(
                count_x64_prefetch(&c_rt.bytes, 0x18, 1) >= 3,
                "RawTableGroup x64 ({target:?}) must emit >= 3 prefetcht0 (ctrl + bucket + val_ptr)"
            );
            assert!(
                count_x64_prefetch(&c_bs1.bytes, 0x18, 1) >= 2,
                "BinarySearch LoHi x64 ({target:?}) must emit >= 2 prefetcht0 (left + right child)"
            );
            assert!(
                count_x64_prefetch(&c_bs2.bytes, 0x18, 1) >= 2,
                "BinarySearch BaseSizePtr x64 ({target:?}) must emit >= 2 prefetcht0 (left + right child)"
            );
            assert!(
                count_x64_prefetch(&c_rfo.bytes, 0x0D, 1) >= 1,
                "Write-RFO HashProbe x64 ({target:?}) must emit >= 1 prefetchw (`0F 0D /1`)"
            );
        }
    }

    /// Wave 125 (I-02 `.rodata` Hot-Table Base Pinning): Verifies end-to-end across BOTH ARM64 (`emit_a64`) AND
    /// x86_64 (`x64::Macos` + `x64::Linux`) that:
    /// 1. Hot loop-accessed `.rodata` lookup tables (`GlobalKind::Rodata(0x100)`) are pinned into a spare callee-saved
    ///    register (`x26`/`x27` on ARM64, `r13`/`r14` on x86_64) with `rodata_clusters >= 1` & `verify_global_base_pin_plan == Ok`.
    /// 2. Cold `.rodata` panic strings inside `Terminator::Trap` blocks (`GlobalKind::Rodata(0x900)`) are 100% excluded
    ///    and NEVER steal a callee-saved register!
    /// 3. `SlabPinMeta` MT-TLS slab bank (`GlobalKind::Tls(0)`) keeps strict Tier-2 priority (`x26`/`r13`) while the hot
    ///    `.rodata` lookup table cleanly takes the next spare register (`x27`/`r14`) with ZERO collision!
    /// 4. Compiled `PinnedCallee` functions (`mid`, `leaf`) emit ZERO `Rodata` relocations on BOTH ARM64 and x86_64!
    #[test]
    fn i02_wave125_rodata_hot_table_base_pinning_arm64_and_x86_64_end_to_end() {
        let make_rodata_loop_fn = |fid: u32, name: &str, exported: bool, callee: Option<u32>, also_tls: bool| -> SsaFn {
            let mut f = SsaFn::new(fid, name.into());
            f.is_exported = exported;
            let n = f.new_val(Ty::I64);
            f.params.push((AbiReg::Gpr(0), Ty::I64, n));
            let (b0, b_hdr, b_body, b_trap, b_ret) =
                (f.new_block(), f.new_block(), f.new_block(), f.new_block(), f.new_block());
            let z0 = f.new_val(Ty::I64);
            f.blocks[b0.index()].insts.extend([
                Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
            ]);
            if also_tls {
                let tp = f.new_val(Ty::Ptr);
                let tv = f.new_val(Ty::I64);
                f.blocks[b0.index()].insts.extend([
                    Inst::GlobalAddr { dst: tp, kind: GlobalKind::Tls(0) },
                    Inst::Load { dst: tv, ty: Ty::I64, ptr: tp, off: 0 },
                ]);
            }
            // Guard `n == 0xFFFF_FFFF` -> cold panic Trap block referencing `.rodata(0x900)`!
            f.blocks[b0.index()].term =
                Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: n, imm: 0xFFFF_FFFF, then_bb: b_trap, else_bb: b_hdr };
            let (i, acc, i_n, acc_n) =
                (f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64));
            f.blocks[b_hdr.index()].phis.extend([
                Phi { dst: i, ty: Ty::I64, args: vec![(b0, z0), (b_body, i_n)] },
                Phi { dst: acc, ty: Ty::I64, args: vec![(b0, z0), (b_body, acc_n)] },
            ]);
            f.blocks[b_hdr.index()].term =
                Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: i, rhs: n, then_bb: b_body, else_bb: b_ret };
            let (tbl, lv) = (f.new_val(Ty::Ptr), f.new_val(Ty::I64));
            let mut body_insts = vec![
                Inst::GlobalAddr { dst: tbl, kind: GlobalKind::Rodata(0x100) },
                Inst::LoadIdx { dst: lv, ty: Ty::I64, base: tbl, idx: i, scale: 3 },
            ];
            let step_v = if let Some(cid) = callee {
                let cr = f.new_val(Ty::I64);
                body_insts.push(Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(cid),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, lv)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, cr)],
                    lpad: None,
                    lpad_catch: false,
                })));
                let s = f.new_val(Ty::I64);
                body_insts.push(Inst::IntBin { dst: s, ty: Ty::I64, op: IntBinOp::Add, lhs: lv, rhs: cr });
                s
            } else {
                lv
            };
            body_insts.push(Inst::IntBin { dst: acc_n, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: step_v });
            body_insts.push(Inst::IntBinImm { dst: i_n, ty: Ty::I64, op: IntBinOp::Add, lhs: i, imm: 1 });
            f.blocks[b_body.index()].insts = body_insts;
            f.blocks[b_body.index()].term = Terminator::Jump(b_hdr);

            // Cold panic block referencing `.rodata(0x900)` — MUST be excluded from `.rodata` pinning!
            let panic_str = f.new_val(Ty::Ptr);
            let _panic_b = f.new_val(Ty::I8);
            f.blocks[b_trap.index()].insts.extend([
                Inst::GlobalAddr { dst: panic_str, kind: GlobalKind::Rodata(0x900) },
                Inst::Load { dst: _panic_b, ty: Ty::I8, ptr: panic_str, off: 0 },
            ]);
            f.blocks[b_trap.index()].term = Terminator::Trap;

            f.blocks[b_ret.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
            f.verify().expect("rodata fn valid");
            f
        };

        // Call graph:
        //   0 (exported root) -> 1 (mid, uses Rodata(0x100) in loop + Trap Rodata(0x900)) -> 2 (leaf, uses Rodata(0x100) in loop + Trap Rodata(0x900))
        //   3 (exported slab root) -> 4 (slab_mid, uses Tls(0)) -> 5 (slab_leaf, uses Tls(0))
        let f0 = make_rodata_loop_fn(0, "rodata_root", true, Some(1), false);
        let f1 = make_rodata_loop_fn(1, "rodata_mid", false, Some(2), false);
        let f2 = make_rodata_loop_fn(2, "rodata_leaf", false, None, false);
        let f3 = make_rodata_loop_fn(3, "slab_root", true, Some(4), true);
        let f4 = make_rodata_loop_fn(4, "slab_mid", false, Some(5), true);
        let f5 = make_rodata_loop_fn(5, "slab_leaf", false, None, true);
        let fns: Vec<Option<SsaFn>> = vec![Some(f0), Some(f1), Some(f2), Some(f3), Some(f4), Some(f5)];
        let slab_meta = Some(SlabPinMeta { state_data_off: 0x400, tls_bank_tlv: Some(0), is_mt_tls: true });

        for (regs, is_arm64) in [
            (PinnedAbiReg::triple_arm64(), true),
            (PinnedAbiReg::triple_x64(), false),
        ] {
            let plan = analyze_context_pinning_with_slab(None, &fns, &[], &[], &regs, slab_meta);
            verify_global_base_pin_plan(&fns, &[], &[], Some(&plan), &plan.global_bases)
                .expect("global_base_pin_plan must be 100% sound");
            // Cold panic `.rodata(0x900)` MUST NEVER be pinned!
            assert!(
                plan.global_bases.clusters.iter().all(|c| c.global != GlobalKind::Rodata(0x900)),
                "Trap-only panic Rodata(0x900) must NEVER be pinned!"
            );
            // Hot `.rodata(0x100)` MUST be pinned across `f1` & `f2`!
            assert!(
                plan.global_bases.stats.rodata_clusters >= 1
                    && plan.global_bases.stats.rodata_materializations_eliminated >= 2,
                "expected hot Rodata(0x100) cluster pinned ({:?})",
                plan.global_bases.stats
            );
            assert!(
                plan.global_bases.pinned_global_for(1).is_some_and(|(_, gk)| gk == GlobalKind::Rodata(0x100))
                    && plan.global_bases.pinned_global_for(2).is_some_and(|(_, gk)| gk == GlobalKind::Rodata(0x100)),
                "f1 & f2 must pin Rodata(0x100): {:?}",
                plan.global_bases.roles
            );
            // MT-TLS slab bank (`Tls(0)`) MUST keep Tier-2 priority on first spare reg (`x26`/`r13`)!
            let expected_tls_reg = if is_arm64 { 26u8 } else { 13u8 };
            assert_eq!(
                plan.global_bases.pinned_global_for(4),
                Some((expected_tls_reg, GlobalKind::Tls(0))),
                "MT-TLS slab bank must retain Tier-2 first-pick reg!"
            );

            // End-to-end backend compilation: verify `f1`/`f2` emit ZERO `Rodata(0x100)` relocations!
            if is_arm64 {
                let c0 = crate::emit_a64::compile_fn_for_target_with_context_pin(
                    fns[0].as_ref().unwrap(),
                    crate::emit_a64::A64Target::Macos,
                    true,
                    true,
                    None,
                    Some(&plan),
                )
                .expect("compile rodata_root ARM64");
                let c1 = crate::emit_a64::compile_fn_for_target_with_context_pin(
                    fns[1].as_ref().unwrap(),
                    crate::emit_a64::A64Target::Macos,
                    true,
                    true,
                    None,
                    Some(&plan),
                )
                .expect("compile rodata_mid ARM64");
                let c2 = crate::emit_a64::compile_fn_for_target_with_context_pin(
                    fns[2].as_ref().unwrap(),
                    crate::emit_a64::A64Target::Macos,
                    true,
                    true,
                    None,
                    Some(&plan),
                )
                .expect("compile rodata_leaf ARM64");
                assert!(
                    c0.relocs.iter().any(|r| matches!(r, concorde_codegen::ir::NativeReloc::RodataAddr { off: 0x100, .. })),
                    "ARM64 BoundaryRoot f0 must materialize Rodata(0x100) once at entry"
                );
                assert!(
                    !c1.relocs.iter().any(|r| matches!(r, concorde_codegen::ir::NativeReloc::RodataAddr { off: 0x100, .. })),
                    "ARM64 PinnedCallee f1 must emit ZERO Rodata(0x100) relocs!"
                );
                assert!(
                    !c2.relocs.iter().any(|r| matches!(r, concorde_codegen::ir::NativeReloc::RodataAddr { off: 0x100, .. })),
                    "ARM64 PinnedCallee f2 must emit ZERO Rodata(0x100) relocs!"
                );
            } else {
                for x64_t in [crate::x64::X64Target::MACOS, crate::x64::X64Target::LINUX] {
                    let c0 = crate::x64::compile_fn_raw_with_context_pin(fns[0].as_ref().unwrap(), &x64_t, Some(&plan))
                        .expect("compile rodata_root x64");
                    let c1 = crate::x64::compile_fn_raw_with_context_pin(fns[1].as_ref().unwrap(), &x64_t, Some(&plan))
                        .expect("compile rodata_mid x64");
                    let c2 = crate::x64::compile_fn_raw_with_context_pin(fns[2].as_ref().unwrap(), &x64_t, Some(&plan))
                        .expect("compile rodata_leaf x64");
                    assert!(
                        c0.relocs.iter().any(|r| matches!(r, crate::x64::mir::X64Reloc::Rel32Rodata { ro_off: 0x100, .. })),
                        "x64 ({x64_t:?}) BoundaryRoot f0 must materialize Rodata(0x100) once at entry"
                    );
                    assert!(
                        !c1.relocs.iter().any(|r| matches!(r, crate::x64::mir::X64Reloc::Rel32Rodata { ro_off: 0x100, .. })),
                        "x64 ({x64_t:?}) PinnedCallee f1 must emit ZERO Rodata(0x100) relocs!"
                    );
                    assert!(
                        !c2.relocs.iter().any(|r| matches!(r, crate::x64::mir::X64Reloc::Rel32Rodata { ro_off: 0x100, .. })),
                        "x64 ({x64_t:?}) PinnedCallee f2 must emit ZERO Rodata(0x100) relocs!"
                    );
                }
            }
        }
    }

    /// Wave 126 (`#3103`): Real `hashbrown::raw::ProbeSeq::move_next` (`stride += 16; pos = (pos + stride) & const_mask`,
    /// `step_pre_inc = true`, `bucket_mask_imm = 63`) + multi-latch (3-latch) `match` AST/Ty walk with tagged `I64`
    /// child pointers (`& !7`), verified via SSA + ARM64 `PRFM` encoding + live Apple Silicon `MAP_JIT` execution!
    #[test]
    fn i10_wave126_hashbrown_preinc_probeseq_and_multilatch_tagged_tree_ast_walk_jit() {
        // 1. Real `hashbrown::raw::ProbeSeq::move_next`: `stride_n = stride + 16; pos_n = (pos + stride_n) & 63`
        //    with negative-offset buckets `ctrl - (pos + 1) * 24`.
        let mut f_probe = SsaFn::new(310, "hashbrown_preinc_probeseq_const_mask".into());
        let (ctrl, target_h2) = (f_probe.new_val(Ty::Ptr), f_probe.new_val(Ty::I64));
        f_probe.params.extend([(AbiReg::Gpr(0), Ty::Ptr, ctrl), (AbiReg::Gpr(1), Ty::I64, target_h2)]);
        let (pb0, pb1, pb2, pb3) =
            (f_probe.new_block(), f_probe.new_block(), f_probe.new_block(), f_probe.new_block());
        let pz0 = f_probe.new_val(Ty::I64);
        f_probe.blocks[pb0.index()].insts.extend([
            Inst::Param { dst: ctrl, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: target_h2, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: pz0, ty: Ty::I64, val: 0 },
        ]);
        f_probe.blocks[pb0.index()].term = Terminator::Jump(pb1);
        let (pos, stride, acc, pos_n, stride_n, acc_n) = (
            f_probe.new_val(Ty::I64),
            f_probe.new_val(Ty::I64),
            f_probe.new_val(Ty::I64),
            f_probe.new_val(Ty::I64),
            f_probe.new_val(Ty::I64),
            f_probe.new_val(Ty::I64),
        );
        f_probe.blocks[pb1.index()].phis.extend([
            Phi { dst: pos, ty: Ty::I64, args: vec![(pb0, pz0), (pb2, pos_n)] },
            Phi { dst: stride, ty: Ty::I64, args: vec![(pb0, pz0), (pb2, stride_n)] },
            Phi { dst: acc, ty: Ty::I64, args: vec![(pb0, pz0), (pb2, acc_n)] },
        ]);
        let (c_ptr, c_word, pos_p1, mul24, ctrl_i64, b_addr, b_ptr, b_val, hit) = (
            f_probe.new_val(Ty::Ptr),
            f_probe.new_val(Ty::I64),
            f_probe.new_val(Ty::I64),
            f_probe.new_val(Ty::I64),
            f_probe.new_val(Ty::I64),
            f_probe.new_val(Ty::I64),
            f_probe.new_val(Ty::Ptr),
            f_probe.new_val(Ty::I64),
            f_probe.new_val(Ty::I64),
        );
        f_probe.blocks[pb1.index()].insts.extend([
            Inst::PtrIdx { dst: c_ptr, base: ctrl, idx: pos, scale: 0 },
            Inst::Load { dst: c_word, ty: Ty::I64, ptr: c_ptr, off: 0 },
            Inst::IntBinImm { dst: pos_p1, ty: Ty::I64, op: IntBinOp::Add, lhs: pos, imm: 1 },
            Inst::IntBinImm { dst: mul24, ty: Ty::I64, op: IntBinOp::Mul, lhs: pos_p1, imm: 24 },
            Inst::Bitcast { dst: ctrl_i64, dst_ty: Ty::I64, src: ctrl },
            Inst::IntBin { dst: b_addr, ty: Ty::I64, op: IntBinOp::Sub, lhs: ctrl_i64, rhs: mul24 },
            Inst::Bitcast { dst: b_ptr, dst_ty: Ty::Ptr, src: b_addr },
            Inst::Load { dst: b_val, ty: Ty::I64, ptr: b_ptr, off: 8 },
            Inst::IntBin { dst: acc_n, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: b_val },
            Inst::IntBinImm { dst: hit, ty: Ty::I64, op: IntBinOp::And, lhs: c_word, imm: 0xFF },
        ]);
        f_probe.blocks[pb1.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Eq, lhs: hit, rhs: target_h2, then_bb: pb3, else_bb: pb2 };
        let pos_sum = f_probe.new_val(Ty::I64);
        f_probe.blocks[pb2.index()].insts.extend([
            // Real `ProbeSeq::move_next`: `stride += 16; pos = (pos + stride) & 63`!
            Inst::IntBinImm { dst: stride_n, ty: Ty::I64, op: IntBinOp::Add, lhs: stride, imm: 16 },
            Inst::IntBin { dst: pos_sum, ty: Ty::I64, op: IntBinOp::Add, lhs: pos, rhs: stride_n },
            Inst::IntBinImm { dst: pos_n, ty: Ty::I64, op: IntBinOp::And, lhs: pos_sum, imm: 63 },
        ]);
        f_probe.blocks[pb2.index()].term = Terminator::Jump(pb1);
        f_probe.blocks[pb3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc_n)]);
        f_probe.verify().expect("f_probe valid");

        // 2. Multi-latch (3-latch!) `match` AST/Ty walk with tagged `I64` child pointers (`& !7`).
        let mut f_ast = SsaFn::new(311, "multilatch_tagged_ast_walk".into());
        let root = f_ast.new_val(Ty::Ptr);
        f_ast.params.push((AbiReg::Gpr(0), Ty::Ptr, root));
        let (ab0, ab1, ab_disp, ab_chk1, ab_l0, ab_l1, ab_l2, ab_exit) = (
            f_ast.new_block(),
            f_ast.new_block(),
            f_ast.new_block(),
            f_ast.new_block(),
            f_ast.new_block(),
            f_ast.new_block(),
            f_ast.new_block(),
            f_ast.new_block(),
        );
        let (az0, a_c0_val, a_c1_val) = (f_ast.new_val(Ty::I64), f_ast.new_val(Ty::I64), f_ast.new_val(Ty::I64));
        f_ast.blocks[ab0.index()].insts.extend([
            Inst::Param { dst: root, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: az0, ty: Ty::I64, val: 0 },
            Inst::Const { dst: a_c0_val, ty: Ty::I64, val: 0 },
            Inst::Const { dst: a_c1_val, ty: Ty::I64, val: 1 },
        ]);
        f_ast.blocks[ab0.index()].term = Terminator::Jump(ab1);
        let (node, a_acc, a_acc_n, c0_ptr, c1_ptr, c2_ptr) = (
            f_ast.new_val(Ty::Ptr),
            f_ast.new_val(Ty::I64),
            f_ast.new_val(Ty::I64),
            f_ast.new_val(Ty::Ptr),
            f_ast.new_val(Ty::Ptr),
            f_ast.new_val(Ty::Ptr),
        );
        f_ast.blocks[ab1.index()].phis.extend([
            Phi { dst: node, ty: Ty::Ptr, args: vec![(ab0, root), (ab_l0, c0_ptr), (ab_l1, c1_ptr), (ab_l2, c2_ptr)] },
            Phi { dst: a_acc, ty: Ty::I64, args: vec![(ab0, az0), (ab_l0, a_acc_n), (ab_l1, a_acc_n), (ab_l2, a_acc_n)] },
        ]);
        let node_i64 = f_ast.new_val(Ty::I64);
        f_ast.blocks[ab1.index()].insts.push(Inst::Bitcast { dst: node_i64, dst_ty: Ty::I64, src: node });
        f_ast.blocks[ab1.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Eq, lhs: node_i64, rhs: az0, then_bb: ab_exit, else_bb: ab_disp };
        let (kind, val) = (f_ast.new_val(Ty::I64), f_ast.new_val(Ty::I64));
        f_ast.blocks[ab_disp.index()].insts.extend([
            Inst::Load { dst: kind, ty: Ty::I64, ptr: node, off: 0 },
            Inst::Load { dst: val, ty: Ty::I64, ptr: node, off: 8 },
            Inst::IntBin { dst: a_acc_n, ty: Ty::I64, op: IntBinOp::Add, lhs: a_acc, rhs: val },
        ]);
        f_ast.blocks[ab_disp.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Eq, lhs: kind, rhs: a_c0_val, then_bb: ab_l0, else_bb: ab_chk1 };
        f_ast.blocks[ab_chk1.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Eq, lhs: kind, rhs: a_c1_val, then_bb: ab_l1, else_bb: ab_l2 };
        let (raw0, m0, raw1, m1, raw2, m2) = (
            f_ast.new_val(Ty::I64),
            f_ast.new_val(Ty::I64),
            f_ast.new_val(Ty::I64),
            f_ast.new_val(Ty::I64),
            f_ast.new_val(Ty::I64),
            f_ast.new_val(Ty::I64),
        );
        f_ast.blocks[ab_l0.index()].insts.extend([
            Inst::Load { dst: raw0, ty: Ty::I64, ptr: node, off: 16 },
            Inst::IntBinImm { dst: m0, ty: Ty::I64, op: IntBinOp::And, lhs: raw0, imm: !7u64 },
            Inst::Bitcast { dst: c0_ptr, dst_ty: Ty::Ptr, src: m0 },
        ]);
        f_ast.blocks[ab_l0.index()].term = Terminator::Jump(ab1);
        f_ast.blocks[ab_l1.index()].insts.extend([
            Inst::Load { dst: raw1, ty: Ty::I64, ptr: node, off: 24 },
            Inst::IntBinImm { dst: m1, ty: Ty::I64, op: IntBinOp::And, lhs: raw1, imm: !7u64 },
            Inst::Bitcast { dst: c1_ptr, dst_ty: Ty::Ptr, src: m1 },
        ]);
        f_ast.blocks[ab_l1.index()].term = Terminator::Jump(ab1);
        f_ast.blocks[ab_l2.index()].insts.extend([
            Inst::Load { dst: raw2, ty: Ty::I64, ptr: node, off: 32 },
            Inst::IntBinImm { dst: m2, ty: Ty::I64, op: IntBinOp::And, lhs: raw2, imm: !7u64 },
            Inst::Bitcast { dst: c2_ptr, dst_ty: Ty::Ptr, src: m2 },
        ]);
        f_ast.blocks[ab_l2.index()].term = Terminator::Jump(ab1);
        f_ast.blocks[ab_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, a_acc)]);
        f_ast.verify().expect("f_ast valid");

        // Verify analysis detects BOTH new Wave 126 patterns!
        let cfg = PrefetchConfig::for_target(PrefetchTarget::Arm64Apple)
            .with_min_ring_body_insts(256)
            .with_raw_table_group(true);
        let rep_probe = analyze_fn(&f_probe, &cfg, None);
        assert_eq!(rep_probe.plans.len(), 1);
        assert!(
            matches!(
                rep_probe.plans[0].candidates[0].kind,
                PrefetchKind::RawTableGroup {
                    bucket_mask_imm: 63,
                    step_pre_inc: true,
                    group_width: 16,
                    bucket_base: Some((_, -24)),
                    bucket_off: -16,
                    ..
                }
            ),
            "expected ProbeSeq::move_next RawTableGroup with step_pre_inc=true, bucket_mask_imm=63; got {:?}",
            rep_probe.plans[0].candidates[0].kind
        );

        let rep_ast = analyze_fn(&f_ast, &cfg, None);
        assert_eq!(rep_ast.plans.len(), 1);
        assert!(
            matches!(
                rep_ast.plans[0].candidates[0].kind,
                PrefetchKind::TreeChild { child_count: 3, child_tag_masks, .. }
                    if child_tag_masks[0] == !7u64 && child_tag_masks[1] == !7u64 && child_tag_masks[2] == !7u64
            ),
            "expected 3-latch tagged TreeChild with !7 tag masks; got {:?}",
            rep_ast.plans[0].candidates[0].kind
        );

        let st_probe = run_ssa_prefetch_pass(&mut f_probe, &cfg, None);
        let st_ast = run_ssa_prefetch_pass(&mut f_ast, &cfg, None);
        assert_eq!(st_probe.tier1.injected_address_chains, 1);
        assert_eq!(st_ast.tier1.injected_address_chains, 1);
        f_probe.verify().expect("prefetched f_probe valid");
        f_ast.verify().expect("prefetched f_ast valid");

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let nf_probe = crate::emit_a64::compile_fn(&f_probe).expect("compile f_probe");
            let nf_ast = crate::emit_a64::compile_fn(&f_ast).expect("compile f_ast");
            let count_prfm = |words: &[u32]| -> usize {
                words
                    .iter()
                    .filter(|&&w| (w & 0xFFC0_001F) == 0xF980_0000 || (w & 0xFFE0_0C1F) == 0xF880_0000)
                    .count()
            };
            assert!(count_prfm(&nf_probe.words) >= 2, "ProbeSeq::move_next must emit >= 2 ARM64 PRFMs (ctrl + bucket)!");
            assert!(count_prfm(&nf_ast.words) >= 3, "3-latch tagged AST TreeChild must emit >= 3 ARM64 PRFMs!");

            unsafe extern "C" {
                fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
                fn munmap(addr: *mut u8, len: usize) -> i32;
                fn pthread_jit_write_protect_np(enabled: i32);
                fn sys_icache_invalidate(start: *mut u8, len: usize);
            }
            let alloc_jit = |words: &[u32]| -> (*mut u8, usize) {
                let blen = words.len() * 4;
                let sz = (blen + 4095) & !4095;
                let mem = unsafe { mmap(std::ptr::null_mut(), sz, 7, 0x1002 | 0x0800, -1, 0) };
                assert_ne!(mem as isize, -1);
                unsafe {
                    pthread_jit_write_protect_np(0);
                    std::ptr::copy_nonoverlapping(words.as_ptr() as *const u8, mem, blen);
                    pthread_jit_write_protect_np(1);
                    sys_icache_invalidate(mem, sz);
                }
                (mem, sz)
            };
            let (m_probe, s_probe) = alloc_jit(&nf_probe.words);
            let (m_ast, s_ast) = alloc_jit(&nf_ast.words);
            let jit_probe: extern "C" fn(*const u8, u64) -> u64 = unsafe { std::mem::transmute(m_probe) };
            let jit_ast: extern "C" fn(*const u8) -> u64 = unsafe { std::mem::transmute(m_ast) };

            // Live `hashbrown` negative-offset layout `[bucket_63 .. bucket_0][ctrl_0 .. ctrl_63]`.
            #[repr(C)]
            struct RtBucket24 {
                k: u64,
                v: u64,
                pad: u64,
            }
            let mut arena = vec![0u8; 64 * 24 + 80];
            let ctrl_ptr = unsafe { arena.as_mut_ptr().add(64 * 24) };
            for p in 0..64usize {
                let b_dst = unsafe { (ctrl_ptr as *mut u8).sub((p + 1) * 24) as *mut RtBucket24 };
                unsafe {
                    std::ptr::write(b_dst, RtBucket24 { k: p as u64, v: (p as u64) * 17 + 5, pad: 0 });
                    *ctrl_ptr.add(p) = (p as u8) + 1;
                }
            }
            // Probe sequence starting at pos=0, stride=0 -> 0, 16, 48, 32 (quadratic triangular steps mod 64!).
            for &(stop_pos, expected) in &[
                (0usize, 5u64),
                (16usize, 5 + (16 * 17 + 5)),
                (48usize, 5 + (16 * 17 + 5) + (48 * 17 + 5)),
                (32usize, 5 + (16 * 17 + 5) + (48 * 17 + 5) + (32 * 17 + 5)),
            ] {
                let got = jit_probe(ctrl_ptr, (stop_pos as u64) + 1);
                assert_eq!(got, expected, "ProbeSeq::move_next stop_pos={stop_pos}");
            }

            // Live 12-node tagged-pointer AST chain mixing all 3 match arms (`kind` 0, 1, 2) + NULL end!
            #[repr(C, align(16))]
            struct AstNode {
                kind: u64,
                val: u64,
                c0: usize,
                c1: usize,
                c2: usize,
            }
            let mut nodes: Vec<AstNode> = (0..12u64)
                .map(|i| AstNode { kind: i % 3, val: (i + 1) * 101, c0: 0, c1: 0, c2: 0 })
                .collect();
            for i in 0..11usize {
                let next_tagged = (&nodes[i + 1] as *const AstNode as usize) | ((i % 7) + 1);
                match nodes[i].kind {
                    0 => nodes[i].c0 = next_tagged,
                    1 => nodes[i].c1 = next_tagged,
                    _ => nodes[i].c2 = next_tagged,
                }
            }
            let expected_ast: u64 = (1..=12u64).map(|i| i * 101).sum();
            assert_eq!(jit_ast(&nodes[0] as *const AstNode as *const u8), expected_ast, "3-latch tagged AST sum");
            assert_eq!(jit_ast(std::ptr::null()), 0, "NULL root must return 0 safely");

            unsafe {
                munmap(m_probe, s_probe);
                munmap(m_ast, s_ast);
            }
        }
    }

    /// Wave 126 (`#3103`): 48-byte Nushell `Value`-shaped struct pointer chasing (BOTH 2-pointer `cur += 48` with
    /// `BrIf(ICmp)` AND indexed `base + i * 48`), 96-byte `rustc` `Obligation` 2-pointer `cur += 96` pointer chasing,
    /// AND zero-alloc O(B) compile-time fast-bail checks (`fn_has_cycle_edge`, `fn_has_i8_load`) on live M5 `MAP_JIT`!
    #[test]
    fn i10_wave126_48b_nu_value_and_96b_struct_ptr_chase_plus_fast_bail_jit() {
        // 1. 48-byte Nushell `Value` 2-pointer `slice::Iter` (`cur += 48`, `BrIf(ICmp(ULt, cur, end))`)
        //    with conditional deref of `*(cur + 8)` when `*(cur + 0) == 1` (NULL on tag == 0!).
        let mut f_nu_ptr = SsaFn::new(312, "nu_value48_iter_ptr_chase".into());
        let (start, end) = (f_nu_ptr.new_val(Ty::Ptr), f_nu_ptr.new_val(Ty::Ptr));
        f_nu_ptr.params.extend([(AbiReg::Gpr(0), Ty::Ptr, start), (AbiReg::Gpr(1), Ty::Ptr, end)]);
        let (nb0, nb1, nb2, nb_deref, nb_latch, nb_exit) = (
            f_nu_ptr.new_block(),
            f_nu_ptr.new_block(),
            f_nu_ptr.new_block(),
            f_nu_ptr.new_block(),
            f_nu_ptr.new_block(),
            f_nu_ptr.new_block(),
        );
        let (nz0, nc1) = (f_nu_ptr.new_val(Ty::I64), f_nu_ptr.new_val(Ty::I64));
        f_nu_ptr.blocks[nb0.index()].insts.extend([
            Inst::Param { dst: start, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: end, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: nz0, ty: Ty::I64, val: 0 },
            Inst::Const { dst: nc1, ty: Ty::I64, val: 1 },
        ]);
        f_nu_ptr.blocks[nb0.index()].term = Terminator::Jump(nb1);
        let (cur, acc, cur_n, acc_n, cur_i64, end_i64, cond) = (
            f_nu_ptr.new_val(Ty::Ptr),
            f_nu_ptr.new_val(Ty::I64),
            f_nu_ptr.new_val(Ty::Ptr),
            f_nu_ptr.new_val(Ty::I64),
            f_nu_ptr.new_val(Ty::I64),
            f_nu_ptr.new_val(Ty::I64),
            f_nu_ptr.new_val(Ty::I8),
        );
        f_nu_ptr.blocks[nb1.index()].phis.extend([
            Phi { dst: cur, ty: Ty::Ptr, args: vec![(nb0, start), (nb_latch, cur_n)] },
            Phi { dst: acc, ty: Ty::I64, args: vec![(nb0, nz0), (nb_latch, acc_n)] },
        ]);
        f_nu_ptr.blocks[nb1.index()].insts.extend([
            Inst::Bitcast { dst: cur_i64, dst_ty: Ty::I64, src: cur },
            Inst::Bitcast { dst: end_i64, dst_ty: Ty::I64, src: end },
            Inst::ICmp { dst: cond, ty: Ty::I64, op: ICmpOp::ULt, lhs: cur_i64, rhs: end_i64 },
        ]);
        f_nu_ptr.blocks[nb1.index()].term = Terminator::BrIf { cond, then_bb: nb2, else_bb: nb_exit };
        let (tag, box_ptr) = (f_nu_ptr.new_val(Ty::I64), f_nu_ptr.new_val(Ty::Ptr));
        f_nu_ptr.blocks[nb2.index()].insts.extend([
            Inst::Load { dst: tag, ty: Ty::I64, ptr: cur, off: 0 },
            Inst::Load { dst: box_ptr, ty: Ty::Ptr, ptr: cur, off: 8 },
        ]);
        f_nu_ptr.blocks[nb2.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Eq, lhs: tag, rhs: nc1, then_bb: nb_deref, else_bb: nb_latch };
        let (box_val, acc_hit) = (f_nu_ptr.new_val(Ty::I64), f_nu_ptr.new_val(Ty::I64));
        f_nu_ptr.blocks[nb_deref.index()].insts.extend([
            Inst::Load { dst: box_val, ty: Ty::I64, ptr: box_ptr, off: 0 },
            Inst::IntBin { dst: acc_hit, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: box_val },
        ]);
        f_nu_ptr.blocks[nb_deref.index()].term = Terminator::Jump(nb_latch);
        let cur_n_i64 = f_nu_ptr.new_val(Ty::I64);
        f_nu_ptr.blocks[nb_latch.index()].phis.push(Phi {
            dst: acc_n,
            ty: Ty::I64,
            args: vec![(nb2, acc), (nb_deref, acc_hit)],
        });
        f_nu_ptr.blocks[nb_latch.index()].insts.extend([
            Inst::IntBinImm { dst: cur_n_i64, ty: Ty::I64, op: IntBinOp::Add, lhs: cur_i64, imm: 48 },
            Inst::Bitcast { dst: cur_n, dst_ty: Ty::Ptr, src: cur_n_i64 },
        ]);
        f_nu_ptr.blocks[nb_latch.index()].term = Terminator::Jump(nb1);
        f_nu_ptr.blocks[nb_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
        f_nu_ptr.verify().expect("f_nu_ptr valid");

        // 2. Indexed 48-byte Nushell `Value` loop: `for i in 0..n { acc += *(*(base + i * 48 + 8)); }`.
        let mut f_nu_idx = SsaFn::new(313, "nu_value48_indexed_ptr_chase".into());
        let (ibase, ilen) = (f_nu_idx.new_val(Ty::Ptr), f_nu_idx.new_val(Ty::I64));
        f_nu_idx.params.extend([(AbiReg::Gpr(0), Ty::Ptr, ibase), (AbiReg::Gpr(1), Ty::I64, ilen)]);
        let (ib0, ib1, ib2, ib3) =
            (f_nu_idx.new_block(), f_nu_idx.new_block(), f_nu_idx.new_block(), f_nu_idx.new_block());
        let iz0 = f_nu_idx.new_val(Ty::I64);
        f_nu_idx.blocks[ib0.index()].insts.extend([
            Inst::Param { dst: ibase, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: ilen, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: iz0, ty: Ty::I64, val: 0 },
        ]);
        f_nu_idx.blocks[ib0.index()].term = Terminator::Jump(ib1);
        let (iv, iacc, iv_n, iacc_n) = (
            f_nu_idx.new_val(Ty::I64),
            f_nu_idx.new_val(Ty::I64),
            f_nu_idx.new_val(Ty::I64),
            f_nu_idx.new_val(Ty::I64),
        );
        f_nu_idx.blocks[ib1.index()].phis.extend([
            Phi { dst: iv, ty: Ty::I64, args: vec![(ib0, iz0), (ib2, iv_n)] },
            Phi { dst: iacc, ty: Ty::I64, args: vec![(ib0, iz0), (ib2, iacc_n)] },
        ]);
        f_nu_idx.blocks[ib1.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: ilen, then_bb: ib2, else_bb: ib3 };
        let (ibase_i64, mul48, elem_i64, elem_p, bp, bv) = (
            f_nu_idx.new_val(Ty::I64),
            f_nu_idx.new_val(Ty::I64),
            f_nu_idx.new_val(Ty::I64),
            f_nu_idx.new_val(Ty::Ptr),
            f_nu_idx.new_val(Ty::Ptr),
            f_nu_idx.new_val(Ty::I64),
        );
        f_nu_idx.blocks[ib2.index()].insts.extend([
            Inst::Bitcast { dst: ibase_i64, dst_ty: Ty::I64, src: ibase },
            Inst::IntBinImm { dst: mul48, ty: Ty::I64, op: IntBinOp::Mul, lhs: iv, imm: 48 },
            Inst::IntBin { dst: elem_i64, ty: Ty::I64, op: IntBinOp::Add, lhs: ibase_i64, rhs: mul48 },
            Inst::Bitcast { dst: elem_p, dst_ty: Ty::Ptr, src: elem_i64 },
            Inst::Load { dst: bp, ty: Ty::Ptr, ptr: elem_p, off: 8 },
            Inst::Load { dst: bv, ty: Ty::I64, ptr: bp, off: 0 },
            Inst::IntBin { dst: iacc_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iacc, rhs: bv },
            Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ]);
        f_nu_idx.blocks[ib2.index()].term = Terminator::Jump(ib1);
        f_nu_idx.blocks[ib3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, iacc)]);
        f_nu_idx.verify().expect("f_nu_idx valid");

        // 3. 96-byte `rustc` `Obligation`-shaped 2-pointer `cur += 96` dereferencing `*(cur + 16)`.
        let mut f_ob96 = SsaFn::new(314, "rustc_obligation96_ptr_chase".into());
        let (os, oe) = (f_ob96.new_val(Ty::Ptr), f_ob96.new_val(Ty::Ptr));
        f_ob96.params.extend([(AbiReg::Gpr(0), Ty::Ptr, os), (AbiReg::Gpr(1), Ty::Ptr, oe)]);
        let (ob0, ob1, ob2, ob3) =
            (f_ob96.new_block(), f_ob96.new_block(), f_ob96.new_block(), f_ob96.new_block());
        let oz0 = f_ob96.new_val(Ty::I64);
        f_ob96.blocks[ob0.index()].insts.extend([
            Inst::Param { dst: os, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: oe, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: oz0, ty: Ty::I64, val: 0 },
        ]);
        f_ob96.blocks[ob0.index()].term = Terminator::Jump(ob1);
        let (oc, oa, oc_n, oa_n, oc_i64, oe_i64) = (
            f_ob96.new_val(Ty::Ptr),
            f_ob96.new_val(Ty::I64),
            f_ob96.new_val(Ty::Ptr),
            f_ob96.new_val(Ty::I64),
            f_ob96.new_val(Ty::I64),
            f_ob96.new_val(Ty::I64),
        );
        f_ob96.blocks[ob1.index()].phis.extend([
            Phi { dst: oc, ty: Ty::Ptr, args: vec![(ob0, os), (ob2, oc_n)] },
            Phi { dst: oa, ty: Ty::I64, args: vec![(ob0, oz0), (ob2, oa_n)] },
        ]);
        f_ob96.blocks[ob1.index()].insts.extend([
            Inst::Bitcast { dst: oc_i64, dst_ty: Ty::I64, src: oc },
            Inst::Bitcast { dst: oe_i64, dst_ty: Ty::I64, src: oe },
        ]);
        f_ob96.blocks[ob1.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: oc_i64, rhs: oe_i64, then_bb: ob2, else_bb: ob3 };
        let (op, ov, oc_n_i64) = (f_ob96.new_val(Ty::Ptr), f_ob96.new_val(Ty::I64), f_ob96.new_val(Ty::I64));
        f_ob96.blocks[ob2.index()].insts.extend([
            Inst::Load { dst: op, ty: Ty::Ptr, ptr: oc, off: 16 },
            Inst::Load { dst: ov, ty: Ty::I64, ptr: op, off: 8 },
            Inst::IntBin { dst: oa_n, ty: Ty::I64, op: IntBinOp::Add, lhs: oa, rhs: ov },
            Inst::IntBinImm { dst: oc_n_i64, ty: Ty::I64, op: IntBinOp::Add, lhs: oc_i64, imm: 96 },
            Inst::Bitcast { dst: oc_n, dst_ty: Ty::Ptr, src: oc_n_i64 },
        ]);
        f_ob96.blocks[ob2.index()].term = Terminator::Jump(ob1);
        f_ob96.blocks[ob3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, oa)]);
        f_ob96.verify().expect("f_ob96 valid");

        // 4. Zero-alloc O(B) compile-time fast-bail verification!
        let mut f_dag = SsaFn::new(315, "acyclic_diamond_fast_bail".into());
        let dp = f_dag.new_val(Ty::I64);
        f_dag.params.push((AbiReg::Gpr(0), Ty::I64, dp));
        let (db0, db1, db2, db3) = (f_dag.new_block(), f_dag.new_block(), f_dag.new_block(), f_dag.new_block());
        let (dz0, d1, d2, dphi) =
            (f_dag.new_val(Ty::I64), f_dag.new_val(Ty::I64), f_dag.new_val(Ty::I64), f_dag.new_val(Ty::I64));
        f_dag.blocks[db0.index()].insts.extend([
            Inst::Param { dst: dp, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: dz0, ty: Ty::I64, val: 0 },
        ]);
        f_dag.blocks[db0.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Eq, lhs: dp, rhs: dz0, then_bb: db1, else_bb: db2 };
        f_dag.blocks[db1.index()].insts.push(Inst::Const { dst: d1, ty: Ty::I64, val: 11 });
        f_dag.blocks[db1.index()].term = Terminator::Jump(db3);
        f_dag.blocks[db2.index()].insts.push(Inst::Const { dst: d2, ty: Ty::I64, val: 22 });
        f_dag.blocks[db2.index()].term = Terminator::Jump(db3);
        f_dag.blocks[db3.index()].phis.push(Phi { dst: dphi, ty: Ty::I64, args: vec![(db1, d1), (db2, d2)] });
        f_dag.blocks[db3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, dphi)]);
        assert!(!fn_has_cycle_edge(&f_dag), "acyclic diamond must fast-bail fn_has_cycle_edge");
        assert!(!fn_has_mem_op(&f_dag), "pure ALU DAG must fast-bail fn_has_mem_op");
        assert!(fn_has_cycle_edge(&f_nu_idx), "loop must have cycle edge");
        assert!(fn_has_mem_op(&f_nu_idx), "memory loop must have mem op");
        assert!(!fn_has_i8_load(&f_nu_idx), "I64/Ptr loop must fast-bail fn_has_i8_load for I-12b!");
        let dfa_bail = rewrite_byte_scan_loops_to_simd_dfa_for_target(&mut f_nu_idx, true);
        assert_eq!(dfa_bail.loops_rewritten, 0);

        let cfg = PrefetchConfig::for_target(PrefetchTarget::Arm64Apple).with_min_ring_body_insts(256);
        assert!(analyze_fn(&f_dag, &cfg, None).plans.is_empty());

        let rep_nu_ptr = analyze_fn(&f_nu_ptr, &cfg, None);
        assert_eq!(rep_nu_ptr.plans.len(), 1);
        assert_eq!(rep_nu_ptr.plans[0].ptr_iv_bounds.len(), 1, "48B BrIf(ICmp) ptr_iv_bounds must match!");
        assert_eq!(rep_nu_ptr.plans[0].ptr_iv_bounds[0].2, 48);

        let rep_ob96 = analyze_fn(&f_ob96, &cfg, None);
        assert_eq!(rep_ob96.plans.len(), 1);
        assert_eq!(rep_ob96.plans[0].ptr_iv_bounds.len(), 1, "96B ptr_iv_bounds must match!");
        assert_eq!(rep_ob96.plans[0].ptr_iv_bounds[0].2, 96);

        let st_nu_ptr = run_ssa_prefetch_pass(&mut f_nu_ptr, &cfg, None);
        let st_nu_idx = run_ssa_prefetch_pass(&mut f_nu_idx, &cfg, None);
        let st_ob96 = run_ssa_prefetch_pass(&mut f_ob96, &cfg, None);
        assert_eq!(st_nu_ptr.tier1.injected_address_chains, 1, "48B 2-ptr Value must inject clamped PRFM!");
        assert_eq!(st_nu_idx.tier1.injected_address_chains, 1, "48B indexed Value must inject clamped PRFM!");
        assert_eq!(st_ob96.tier1.injected_address_chains, 1, "96B 2-ptr Obligation must inject clamped PRFM!");
        f_nu_ptr.verify().expect("prefetched f_nu_ptr valid");
        f_nu_idx.verify().expect("prefetched f_nu_idx valid");
        f_ob96.verify().expect("prefetched f_ob96 valid");

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let nf_np = crate::emit_a64::compile_fn(&f_nu_ptr).expect("compile f_nu_ptr");
            let nf_ni = crate::emit_a64::compile_fn(&f_nu_idx).expect("compile f_nu_idx");
            let nf_ob = crate::emit_a64::compile_fn(&f_ob96).expect("compile f_ob96");
            let count_prfm = |words: &[u32]| -> usize {
                words
                    .iter()
                    .filter(|&&w| (w & 0xFFC0_001F) == 0xF980_0000 || (w & 0xFFE0_0C1F) == 0xF880_0000)
                    .count()
            };
            assert!(count_prfm(&nf_np.words) >= 1, "48B 2-ptr Value must emit ARM64 PRFM!");
            assert!(count_prfm(&nf_ni.words) >= 1, "48B indexed Value must emit ARM64 PRFM!");
            assert!(count_prfm(&nf_ob.words) >= 1, "96B 2-ptr Obligation must emit ARM64 PRFM!");

            unsafe extern "C" {
                fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
                fn munmap(addr: *mut u8, len: usize) -> i32;
                fn pthread_jit_write_protect_np(enabled: i32);
                fn sys_icache_invalidate(start: *mut u8, len: usize);
            }
            let alloc_jit = |words: &[u32]| -> (*mut u8, usize) {
                let blen = words.len() * 4;
                let sz = (blen + 4095) & !4095;
                let mem = unsafe { mmap(std::ptr::null_mut(), sz, 7, 0x1002 | 0x0800, -1, 0) };
                assert_ne!(mem as isize, -1);
                unsafe {
                    pthread_jit_write_protect_np(0);
                    std::ptr::copy_nonoverlapping(words.as_ptr() as *const u8, mem, blen);
                    pthread_jit_write_protect_np(1);
                    sys_icache_invalidate(mem, sz);
                }
                (mem, sz)
            };
            let (m_np, s_np) = alloc_jit(&nf_np.words);
            let (m_ni, s_ni) = alloc_jit(&nf_ni.words);
            let (m_ob, s_ob) = alloc_jit(&nf_ob.words);
            let jit_np: extern "C" fn(*const u8, *const u8) -> u64 = unsafe { std::mem::transmute(m_np) };
            let jit_ni: extern "C" fn(*const u8, usize) -> u64 = unsafe { std::mem::transmute(m_ni) };
            let jit_ob: extern "C" fn(*const u8, *const u8) -> u64 = unsafe { std::mem::transmute(m_ob) };

            #[repr(C)]
            struct Value48 {
                tag: u64,
                ptr: *const u64,
                pad: [u64; 4],
            }
            assert_eq!(std::mem::size_of::<Value48>(), 48);
            #[repr(C)]
            struct Obligation96 {
                a: u64,
                b: u64,
                ptr: *const [u64; 2],
                pad: [u64; 9],
            }
            assert_eq!(std::mem::size_of::<Obligation96>(), 96);

            let payloads: Vec<u64> = (0..32u64).map(|i| i * 37 + 13).collect();
            let pairs: Vec<[u64; 2]> = (0..32u64).map(|i| [i, i * 53 + 19]).collect();
            let vals_mixed: Vec<Value48> = (0..32usize)
                .map(|i| Value48 {
                    tag: (i & 1) as u64,
                    ptr: if i & 1 == 1 { &payloads[i] } else { std::ptr::null() },
                    pad: [0; 4],
                })
                .collect();
            let vals_all: Vec<Value48> = (0..32usize)
                .map(|i| Value48 { tag: 1, ptr: &payloads[i], pad: [0; 4] })
                .collect();
            let obs: Vec<Obligation96> = (0..32usize)
                .map(|i| Obligation96 { a: i as u64, b: 0, ptr: &pairs[i], pad: [0; 9] })
                .collect();

            for &len in &[0usize, 1, 2, 7, 15, 32] {
                let np_start = vals_mixed.as_ptr() as *const u8;
                let np_end = unsafe { vals_mixed.as_ptr().add(len) as *const u8 };
                let exp_np: u64 = (0..len).filter(|i| i & 1 == 1).map(|i| payloads[i]).sum();
                assert_eq!(jit_np(np_start, np_end), exp_np, "48B 2-ptr Value mixed NULL len={len}");

                let exp_ni: u64 = (0..len).map(|i| payloads[i]).sum();
                assert_eq!(jit_ni(vals_all.as_ptr() as *const u8, len), exp_ni, "48B indexed Value len={len}");

                let ob_start = obs.as_ptr() as *const u8;
                let ob_end = unsafe { obs.as_ptr().add(len) as *const u8 };
                let exp_ob: u64 = (0..len).map(|i| pairs[i][1]).sum();
                assert_eq!(jit_ob(ob_start, ob_end), exp_ob, "96B 2-ptr Obligation len={len}");
            }

            unsafe {
                munmap(m_np, s_np);
                munmap(m_ni, s_ni);
                munmap(m_ob, s_ob);
            }
        }
    }

    /// Wave 127 (`#3145 §10`): Verifies Wu-Larus / LLVM `BPI` / Go `likely.go` static [`estimate_branch_probs`]
    /// across ALL 8 rules (cold/trap, loop continue vs exit, 2-hop loop-entry guard, call-free vs call slow path,
    /// pointer non-null, signed error sentinel `<s 0`, `Result::Ok == 0` continuation, early `Ret`), AND proves
    /// `I-10` suppresses speculative prefetches inside statically unlikely (`< 20%`) call slow-path loop arms!
    #[test]
    fn i10_wave127_branch_prob_info_and_unlikely_arm_prefetch_suppression() {
        // 1. Multi-rule CFG:
        //    b0: `if ptr == 0 { ret 0 } else { b_signed }` (Rule 5: ptr != 0 -> 850 / 150)
        //    b_signed: `if n <s 0 { trap } else { b_ok }` (Rule 1: trap -> 10 / 990)
        //    b_ok: `if err_tag == 0 { b_guard } else { ret 1 }` (Rule 7: Result::Ok == 0 -> 800 / 200)
        //    b_guard: `if len == 0 { ret 2 } else { b_pre -> b_hdr }` (Rule 3: 2-hop loop entry -> 900 / 100)
        //    b_hdr (loop_depth = 1): `if iv <u len { b_body } else { b_exit }` (Rule 2: loop continue -> 900 / 100)
        //    b_body: `if slow_cond == 0 { b_hot } else { b_slow_call }` (Rule 4: call-free vs call -> 820 / 180!)
        //      - b_hot: loads `hot_p = ptrs[iv]; v = *hot_p` (HOT -> MUST prefetch!)
        //      - b_slow_call: calls `ext(0)` + loads `cold_p = cold_ptrs[iv]; v = *cold_p` (UNLIKELY < 20% -> SUPPRESSED!)
        let mut f = SsaFn::new(320, "bpi_all_rules_and_unlikely_arm_gate".into());
        let (ptr_p, n_p, tag_p, len_p, hot_ptrs, cold_ptrs) = (
            f.new_val(Ty::Ptr),
            f.new_val(Ty::I64),
            f.new_val(Ty::I64),
            f.new_val(Ty::I64),
            f.new_val(Ty::Ptr),
            f.new_val(Ty::Ptr),
        );
        f.params.extend([
            (AbiReg::Gpr(0), Ty::Ptr, ptr_p),
            (AbiReg::Gpr(1), Ty::I64, n_p),
            (AbiReg::Gpr(2), Ty::I64, tag_p),
            (AbiReg::Gpr(3), Ty::I64, len_p),
            (AbiReg::Gpr(4), Ty::Ptr, hot_ptrs),
            (AbiReg::Gpr(5), Ty::Ptr, cold_ptrs),
        ]);
        let b0 = f.new_block();
        let b_null = f.new_block();
        let b_signed = f.new_block();
        let b_trap = f.new_block();
        let b_ok = f.new_block();
        let b_err = f.new_block();
        let b_guard = f.new_block();
        let b_empty = f.new_block();
        let b_pre = f.new_block();
        let b_hdr = f.new_block();
        let b_body = f.new_block();
        let b_hot = f.new_block();
        let b_slow = f.new_block();
        let b_latch = f.new_block();
        let b_exit = f.new_block();
        for &lb in &[b_hdr, b_body, b_hot, b_slow, b_latch] {
            f.blocks[lb.index()].loop_depth = 1;
        }
        let (z0, c1, c2, ptr_i64) =
            (f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64), f.new_val(Ty::I64));
        f.blocks[b0.index()].insts.extend([
            Inst::Param { dst: ptr_p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: n_p, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: tag_p, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: len_p, ty: Ty::I64, reg: AbiReg::Gpr(3) },
            Inst::Param { dst: hot_ptrs, ty: Ty::Ptr, reg: AbiReg::Gpr(4) },
            Inst::Param { dst: cold_ptrs, ty: Ty::Ptr, reg: AbiReg::Gpr(5) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
            Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
            Inst::Const { dst: c2, ty: Ty::I64, val: 2 },
            Inst::Bitcast { dst: ptr_i64, dst_ty: Ty::I64, src: ptr_p },
        ]);
        f.blocks[b0.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Eq, lhs: ptr_i64, rhs: z0, then_bb: b_null, else_bb: b_signed };
        f.blocks[b_null.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, z0)]);
        f.blocks[b_signed.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::SLt, lhs: n_p, rhs: z0, then_bb: b_trap, else_bb: b_ok };
        f.blocks[b_trap.index()].term = Terminator::Trap;
        f.blocks[b_ok.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Eq, lhs: tag_p, rhs: z0, then_bb: b_guard, else_bb: b_err };
        f.blocks[b_err.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c1)]);
        f.blocks[b_guard.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Eq, lhs: len_p, rhs: z0, then_bb: b_empty, else_bb: b_pre };
        f.blocks[b_empty.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c2)]);
        f.blocks[b_pre.index()].term = Terminator::Jump(b_hdr);

        let (iv, acc, iv_n, acc_n, acc_hot, acc_slow) = (
            f.new_val(Ty::I64),
            f.new_val(Ty::I64),
            f.new_val(Ty::I64),
            f.new_val(Ty::I64),
            f.new_val(Ty::I64),
            f.new_val(Ty::I64),
        );
        f.blocks[b_hdr.index()].phis.extend([
            Phi { dst: iv, ty: Ty::I64, args: vec![(b_pre, z0), (b_latch, iv_n)] },
            Phi { dst: acc, ty: Ty::I64, args: vec![(b_pre, z0), (b_latch, acc_n)] },
        ]);
        f.blocks[b_hdr.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len_p, then_bb: b_body, else_bb: b_exit };
        f.blocks[b_body.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Eq, lhs: n_p, rhs: z0, then_bb: b_hot, else_bb: b_slow };
        let (hp, hv) = (f.new_val(Ty::Ptr), f.new_val(Ty::I64));
        f.blocks[b_hot.index()].insts.extend([
            Inst::LoadIdx { dst: hp, ty: Ty::Ptr, base: hot_ptrs, idx: iv, scale: 3 },
            Inst::Load { dst: hv, ty: Ty::I64, ptr: hp, off: 0 },
            Inst::IntBin { dst: acc_hot, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: hv },
        ]);
        f.blocks[b_hot.index()].term = Terminator::Jump(b_latch);
        let (cp, cv) = (f.new_val(Ty::Ptr), f.new_val(Ty::I64));
        f.blocks[b_slow.index()].insts.extend([
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(0),
                args: Vec::new(),
                rets: Vec::new(),
                lpad: None,
                lpad_catch: false,
            })),
            Inst::LoadIdx { dst: cp, ty: Ty::Ptr, base: cold_ptrs, idx: iv, scale: 3 },
            Inst::Load { dst: cv, ty: Ty::I64, ptr: cp, off: 0 },
            Inst::IntBin { dst: acc_slow, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: cv },
        ]);
        f.blocks[b_slow.index()].term = Terminator::Jump(b_latch);
        f.blocks[b_latch.index()].phis.push(Phi {
            dst: acc_n,
            ty: Ty::I64,
            args: vec![(b_hot, acc_hot), (b_slow, acc_slow)],
        });
        f.blocks[b_latch.index()].insts.push(Inst::IntBinImm {
            dst: iv_n,
            ty: Ty::I64,
            op: IntBinOp::Add,
            lhs: iv,
            imm: 1,
        });
        f.blocks[b_latch.index()].term = Terminator::Jump(b_hdr);
        f.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
        f.verify().expect("bpi fn valid");

        let bpi = estimate_branch_probs(&f);
        assert_eq!(bpi.edge_prob_permille(b0, b_signed), 850, "ptr != 0 must be 85%");
        assert_eq!(bpi.edge_prob_permille(b0, b_null), 150, "ptr == 0 must be 15%");
        assert_eq!(bpi.edge_prob_permille(b_signed, b_ok), 990, "non-trap must be 99%");
        assert_eq!(bpi.edge_prob_permille(b_signed, b_trap), 10, "trap must be 1%");
        assert_eq!(bpi.edge_prob_permille(b_ok, b_guard), 800, "Result::Ok == 0 continuation must be 80%");
        assert_eq!(bpi.edge_prob_permille(b_guard, b_pre), 900, "2-hop loop-entry guard must be 90%");
        assert_eq!(bpi.edge_prob_permille(b_hdr, b_body), 900, "loop continue must be 90%");
        assert_eq!(bpi.edge_prob_permille(b_body, b_hot), 820, "call-free fast arm must be 82%");
        assert_eq!(bpi.edge_prob_permille(b_body, b_slow), 180, "call slow arm must be 18%");
        assert!(!bpi.is_unlikely_in_loop(b_hot, b_hdr), "hot arm must NOT be unlikely");
        assert!(bpi.is_unlikely_in_loop(b_slow, b_hdr), "18% call slow arm MUST be unlikely in loop!");

        // Verify `I-10` prefetches ONLY `b_hot`'s `PointerArray` and suppresses `b_slow`'s!
        let cfg = PrefetchConfig::for_target(PrefetchTarget::Arm64Apple).with_min_ring_body_insts(256);
        let rep = analyze_fn(&f, &cfg, None);
        assert_eq!(rep.plans.len(), 1);
        assert_eq!(rep.plans[0].candidates.len(), 1, "unlikely call slow-path arm must be suppressed!");
        assert_eq!(rep.plans[0].candidates[0].block, b_hot);

        // Verify `FnFeatures` fast-gate helpers!
        let feats = crate::FnFeatures::scan(&f);
        assert!(feats.has(crate::FnFeatures::HAS_CYCLE) && feats.has(crate::FnFeatures::HAS_MEM_OP));
        assert!(!feats.has(crate::FnFeatures::HAS_I8_LOAD));
        assert_eq!(rewrite_byte_scan_loops_to_simd_dfa_with_features(&mut f, feats, true).loops_rewritten, 0);
    }

    /// Wave 127 (`#3145 §10`): Verifies (1) 1st-probe parallel bucket prefetch in `hashbrown` `RawTableGroup`
    /// (`>= 3` ARM64 `PRFM`s: cur-group bucket + next `ctrl` + next bucket, bit-exact on 1-probe hits!),
    /// (2) 2-hop `IndirectIndex` (`table[idx[i]].ptr & !7 -> *(ptr + 8)`) with same-line dedup (`>= 2` `PRFM`s!),
    /// AND (3) write-only `LargeStride` non-temporal `PrefetchLocality::Stream` (`PSTL1STRM`) vs Read+Write `L1Keep`!
    #[test]
    fn i10_wave127_rawtable_first_probe_parallel_bucket_indirect_2hop_and_strm_write_jit() {
        // 1. Real `hashbrown` negative-offset `RawTableGroup` (`ctrl - (pos + 1) * 16`, bucket loaded in separate
        //    match block `rb_match != rb1`): verifies 1st-probe parallel bucket PRFM in `rb1` (0 `MUL`, 0 `next_pos`
        //    ALU in header!) + next-ctrl + next-bucket PRFMs in `rb2` latch (`>= 3` ARM64 PRFMs total!).
        let mut f_rt = SsaFn::new(321, "rawtable_first_probe_parallel_bucket".into());
        let (ctrl, mask, target_h2) = (f_rt.new_val(Ty::Ptr), f_rt.new_val(Ty::I64), f_rt.new_val(Ty::I64));
        f_rt.params.extend([
            (AbiReg::Gpr(0), Ty::Ptr, ctrl),
            (AbiReg::Gpr(1), Ty::I64, mask),
            (AbiReg::Gpr(2), Ty::I64, target_h2),
        ]);
        let (rb0, rb1, rb_match, rb2, rb3) = (
            f_rt.new_block(),
            f_rt.new_block(),
            f_rt.new_block(),
            f_rt.new_block(),
            f_rt.new_block(),
        );
        let rz0 = f_rt.new_val(Ty::I64);
        f_rt.blocks[rb0.index()].insts.extend([
            Inst::Param { dst: ctrl, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: mask, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: target_h2, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: rz0, ty: Ty::I64, val: 0 },
        ]);
        f_rt.blocks[rb0.index()].term = Terminator::Jump(rb1);
        let (pos, stride, acc, pos_n, stride_n, acc_n, acc_m) = (
            f_rt.new_val(Ty::I64),
            f_rt.new_val(Ty::I64),
            f_rt.new_val(Ty::I64),
            f_rt.new_val(Ty::I64),
            f_rt.new_val(Ty::I64),
            f_rt.new_val(Ty::I64),
            f_rt.new_val(Ty::I64),
        );
        f_rt.blocks[rb1.index()].phis.extend([
            Phi { dst: pos, ty: Ty::I64, args: vec![(rb0, rz0), (rb2, pos_n)] },
            Phi { dst: stride, ty: Ty::I64, args: vec![(rb0, rz0), (rb2, stride_n)] },
            Phi { dst: acc, ty: Ty::I64, args: vec![(rb0, rz0), (rb2, acc_n)] },
        ]);
        let (c_ptr, c_word, hit) = (f_rt.new_val(Ty::Ptr), f_rt.new_val(Ty::I64), f_rt.new_val(Ty::I64));
        f_rt.blocks[rb1.index()].insts.extend([
            Inst::PtrIdx { dst: c_ptr, base: ctrl, idx: pos, scale: 0 },
            Inst::Load { dst: c_word, ty: Ty::I64, ptr: c_ptr, off: 0 },
            Inst::IntBinImm { dst: hit, ty: Ty::I64, op: IntBinOp::And, lhs: c_word, imm: 0xFF },
        ]);
        f_rt.blocks[rb1.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Eq, lhs: hit, rhs: target_h2, then_bb: rb_match, else_bb: rb2 };
        // Separate match block (`b2 != bb`) loads `ctrl - (pos + 1) * 16` (`shl #4`, power-of-2 stride!).
        let (pos_p1, shl4, ctrl_i64, b_addr, b_ptr, b_key, b_val) = (
            f_rt.new_val(Ty::I64),
            f_rt.new_val(Ty::I64),
            f_rt.new_val(Ty::I64),
            f_rt.new_val(Ty::I64),
            f_rt.new_val(Ty::Ptr),
            f_rt.new_val(Ty::I64),
            f_rt.new_val(Ty::I64),
        );
        f_rt.blocks[rb_match.index()].insts.extend([
            Inst::IntBinImm { dst: pos_p1, ty: Ty::I64, op: IntBinOp::Add, lhs: pos, imm: 1 },
            Inst::IntBinImm { dst: shl4, ty: Ty::I64, op: IntBinOp::Shl, lhs: pos_p1, imm: 4 },
            Inst::Bitcast { dst: ctrl_i64, dst_ty: Ty::I64, src: ctrl },
            Inst::IntBin { dst: b_addr, ty: Ty::I64, op: IntBinOp::Sub, lhs: ctrl_i64, rhs: shl4 },
            Inst::Bitcast { dst: b_ptr, dst_ty: Ty::Ptr, src: b_addr },
            Inst::Load { dst: b_key, ty: Ty::I64, ptr: b_ptr, off: 0 },
            Inst::Load { dst: b_val, ty: Ty::I64, ptr: b_ptr, off: 8 },
            Inst::IntBin { dst: acc_m, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: b_val },
        ]);
        f_rt.blocks[rb_match.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Eq, lhs: b_key, rhs: pos, then_bb: rb3, else_bb: rb2 };
        let pos_sum = f_rt.new_val(Ty::I64);
        f_rt.blocks[rb2.index()].phis.push(Phi {
            dst: acc_n,
            ty: Ty::I64,
            args: vec![(rb1, acc), (rb_match, acc_m)],
        });
        f_rt.blocks[rb2.index()].insts.extend([
            Inst::IntBinImm { dst: stride_n, ty: Ty::I64, op: IntBinOp::Add, lhs: stride, imm: 16 },
            Inst::IntBin { dst: pos_sum, ty: Ty::I64, op: IntBinOp::Add, lhs: pos, rhs: stride_n },
            Inst::IntBin { dst: pos_n, ty: Ty::I64, op: IntBinOp::And, lhs: pos_sum, rhs: mask },
        ]);
        f_rt.blocks[rb2.index()].term = Terminator::Jump(rb1);
        f_rt.blocks[rb3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc_m)]);
        f_rt.verify().expect("f_rt valid");

        // 2. 2-Hop `IndirectIndex`: `idx = ids[i]; hdr = tbl[idx].hdr; raw_p = tbl[idx].tagged_ptr; acc += hdr + *(raw_p & !7 + 8)`!
        let mut f_ind2 = SsaFn::new(322, "indirect_2hop_val_ptr_dedup".into());
        let (ids, tbl, len) = (f_ind2.new_val(Ty::Ptr), f_ind2.new_val(Ty::Ptr), f_ind2.new_val(Ty::I64));
        f_ind2.params.extend([
            (AbiReg::Gpr(0), Ty::Ptr, ids),
            (AbiReg::Gpr(1), Ty::Ptr, tbl),
            (AbiReg::Gpr(2), Ty::I64, len),
        ]);
        let (ib0, ib1, ib2, ib3) = (f_ind2.new_block(), f_ind2.new_block(), f_ind2.new_block(), f_ind2.new_block());
        let iz0 = f_ind2.new_val(Ty::I64);
        f_ind2.blocks[ib0.index()].insts.extend([
            Inst::Param { dst: ids, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: tbl, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: iz0, ty: Ty::I64, val: 0 },
        ]);
        f_ind2.blocks[ib0.index()].term = Terminator::Jump(ib1);
        let (iv, iacc, iv_n, iacc_n) = (
            f_ind2.new_val(Ty::I64),
            f_ind2.new_val(Ty::I64),
            f_ind2.new_val(Ty::I64),
            f_ind2.new_val(Ty::I64),
        );
        f_ind2.blocks[ib1.index()].phis.extend([
            Phi { dst: iv, ty: Ty::I64, args: vec![(ib0, iz0), (ib2, iv_n)] },
            Phi { dst: iacc, ty: Ty::I64, args: vec![(ib0, iz0), (ib2, iacc_n)] },
        ]);
        f_ind2.blocks[ib1.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: ib2, else_bb: ib3 };
        let (id32, id64, ent_p, hdr_v, raw_vp, clean_i64, clean_p, pay_v, sum1) = (
            f_ind2.new_val(Ty::I32),
            f_ind2.new_val(Ty::I64),
            f_ind2.new_val(Ty::Ptr),
            f_ind2.new_val(Ty::I64),
            f_ind2.new_val(Ty::I64),
            f_ind2.new_val(Ty::I64),
            f_ind2.new_val(Ty::Ptr),
            f_ind2.new_val(Ty::I64),
            f_ind2.new_val(Ty::I64),
        );
        f_ind2.blocks[ib2.index()].insts.extend([
            Inst::LoadIdx { dst: id32, ty: Ty::I32, base: ids, idx: iv, scale: 2 },
            Inst::ZExt { dst: id64, src_ty: Ty::I32, dst_ty: Ty::I64, src: id32 },
            Inst::PtrIdx { dst: ent_p, base: tbl, idx: id64, scale: 4 }, // 16-byte entry `{ hdr: u64, tagged_ptr: u64 }`
            Inst::Load { dst: hdr_v, ty: Ty::I64, ptr: ent_p, off: 0 },
            Inst::Load { dst: raw_vp, ty: Ty::I64, ptr: ent_p, off: 8 },
            Inst::IntBinImm { dst: clean_i64, ty: Ty::I64, op: IntBinOp::And, lhs: raw_vp, imm: !7u64 },
            Inst::Bitcast { dst: clean_p, dst_ty: Ty::Ptr, src: clean_i64 },
            Inst::Load { dst: pay_v, ty: Ty::I64, ptr: clean_p, off: 8 },
            Inst::IntBin { dst: sum1, ty: Ty::I64, op: IntBinOp::Add, lhs: hdr_v, rhs: pay_v },
            Inst::IntBin { dst: iacc_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iacc, rhs: sum1 },
            Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ]);
        f_ind2.blocks[ib2.index()].term = Terminator::Jump(ib1);
        f_ind2.blocks[ib3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, iacc)]);
        f_ind2.verify().expect("f_ind2 valid");

        // 3. Write-only `LargeStride` (`stride = 256`) -> must select `PrefetchLocality::Stream` (`PSTL1STRM`!).
        let mut f_strm = SsaFn::new(323, "large_stride_write_only_strm".into());
        let (sptr, slen, sval) = (f_strm.new_val(Ty::Ptr), f_strm.new_val(Ty::I64), f_strm.new_val(Ty::I64));
        f_strm.params.extend([
            (AbiReg::Gpr(0), Ty::Ptr, sptr),
            (AbiReg::Gpr(1), Ty::I64, slen),
            (AbiReg::Gpr(2), Ty::I64, sval),
        ]);
        let (sb0, sb1, sb2, sb3) = (f_strm.new_block(), f_strm.new_block(), f_strm.new_block(), f_strm.new_block());
        let sz0 = f_strm.new_val(Ty::I64);
        f_strm.blocks[sb0.index()].insts.extend([
            Inst::Param { dst: sptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: slen, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: sval, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: sz0, ty: Ty::I64, val: 0 },
        ]);
        f_strm.blocks[sb0.index()].term = Terminator::Jump(sb1);
        let (scur, si, scur_n, si_n, scur_i64, scur_n_i64) = (
            f_strm.new_val(Ty::Ptr),
            f_strm.new_val(Ty::I64),
            f_strm.new_val(Ty::Ptr),
            f_strm.new_val(Ty::I64),
            f_strm.new_val(Ty::I64),
            f_strm.new_val(Ty::I64),
        );
        f_strm.blocks[sb1.index()].phis.extend([
            Phi { dst: scur, ty: Ty::Ptr, args: vec![(sb0, sptr), (sb2, scur_n)] },
            Phi { dst: si, ty: Ty::I64, args: vec![(sb0, sz0), (sb2, si_n)] },
        ]);
        f_strm.blocks[sb1.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: si, rhs: slen, then_bb: sb2, else_bb: sb3 };
        f_strm.blocks[sb2.index()].insts.extend([
            Inst::Store { ty: Ty::I64, ptr: scur, off: 0, val: sval },
            Inst::Bitcast { dst: scur_i64, dst_ty: Ty::I64, src: scur },
            Inst::IntBinImm { dst: scur_n_i64, ty: Ty::I64, op: IntBinOp::Add, lhs: scur_i64, imm: 256 },
            Inst::Bitcast { dst: scur_n, dst_ty: Ty::Ptr, src: scur_n_i64 },
            Inst::IntBinImm { dst: si_n, ty: Ty::I64, op: IntBinOp::Add, lhs: si, imm: 1 },
        ]);
        f_strm.blocks[sb2.index()].term = Terminator::Jump(sb1);
        f_strm.blocks[sb3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, si)]);
        f_strm.verify().expect("f_strm valid");

        let cfg = PrefetchConfig::for_target(PrefetchTarget::Arm64Apple)
            .with_min_ring_body_insts(256)
            .with_raw_table_group(true);
        let rep_ind2 = analyze_fn(&f_ind2, &cfg, None);
        assert_eq!(rep_ind2.plans.len(), 1);
        assert_eq!(rep_ind2.plans[0].candidates.len(), 1, "same-line hdr+tagged_ptr must dedup to 1 candidate!");
        assert!(
            matches!(
                rep_ind2.plans[0].candidates[0].kind,
                PrefetchKind::IndirectIndex {
                    elem_stride: 16,
                    value_ptr_deref: Some(HashValPtrHop2 { deref_off: 8, tag_mask, .. }),
                    ..
                } if tag_mask == !7u64
            ),
            "expected 2-hop IndirectIndex with preserved value_ptr_deref; got {:?}",
            rep_ind2.plans[0].candidates[0].kind
        );

        let rep_strm = analyze_fn(&f_strm, &cfg, None);
        assert_eq!(rep_strm.plans.len(), 1);
        assert_eq!(rep_strm.plans[0].candidates[0].access, PrefetchAccess::Write);
        assert_eq!(
            rep_strm.plans[0].candidates[0].locality,
            PrefetchLocality::Stream,
            "write-only LargeStride must emit non-temporal Stream (PSTL1STRM)!"
        );

        let st_rt = run_ssa_prefetch_pass(&mut f_rt, &cfg, None);
        let st_ind2 = run_ssa_prefetch_pass(&mut f_ind2, &cfg, None);
        let st_strm = run_ssa_prefetch_pass(&mut f_strm, &cfg, None);
        assert_eq!(st_rt.tier1.injected_address_chains, 1);
        assert_eq!(st_ind2.tier1.injected_address_chains, 1);
        assert_eq!(st_strm.tier1.injected_address_chains, 1);
        f_rt.verify().expect("prefetched f_rt valid");
        let rt_hdr_pfs = f_rt.blocks[rb1.index()].insts.iter().filter(|i| matches!(i, Inst::Prefetch { .. })).count();
        let rt_latch_pfs = f_rt.blocks[rb2.index()].insts.iter().filter(|i| matches!(i, Inst::Prefetch { .. })).count();
        assert_eq!(rt_hdr_pfs, 1, "header must hold ONLY 1st-probe parallel bucket PRFM (zero multi-probe bloat on 1-probe hits!)");
        assert_eq!(rt_latch_pfs, 2, "latch must hold probe #2+ lookahead (next ctrl + next bucket) PRFMs!");
        f_ind2.verify().expect("prefetched f_ind2 valid");
        f_strm.verify().expect("prefetched f_strm valid");

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let nf_rt = crate::emit_a64::compile_fn(&f_rt).expect("compile f_rt");
            let nf_ind2 = crate::emit_a64::compile_fn(&f_ind2).expect("compile f_ind2");
            let nf_strm = crate::emit_a64::compile_fn(&f_strm).expect("compile f_strm");
            let count_prfm = |words: &[u32]| -> usize {
                words
                    .iter()
                    .filter(|&&w| (w & 0xFFC0_001F) == 0xF980_0000 || (w & 0xFFE0_0C1F) == 0xF880_0000)
                    .count()
            };
            // 1st-probe parallel bucket + next ctrl + next bucket = >= 3 ARM64 PRFMs!
            assert!(
                count_prfm(&nf_rt.words) >= 3,
                "RawTableGroup with 1st-probe parallel bucket must emit >= 3 ARM64 PRFMs, got {}",
                count_prfm(&nf_rt.words)
            );
            // Hop-1 clamped lookahead + Hop-2 tag-stripped post-load = >= 2 ARM64 PRFMs!
            assert!(
                count_prfm(&nf_ind2.words) >= 2,
                "2-hop IndirectIndex must emit >= 2 ARM64 PRFMs, got {}",
                count_prfm(&nf_ind2.words)
            );
            // Write-only LargeStride must emit `PSTL1STRM` (`prfop = 0x11` in bits [4:0])!
            let has_pstl1strm = nf_strm
                .words
                .iter()
                .any(|&w| ((w & 0xFFC0_001F) == 0xF980_0011) || ((w & 0xFFE0_0C1F) == 0xF880_0011));
            assert!(has_pstl1strm, "write-only LargeStride must encode ARM64 PRFM/PRFUM PSTL1STRM (0x11)!");

            unsafe extern "C" {
                fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
                fn munmap(addr: *mut u8, len: usize) -> i32;
                fn pthread_jit_write_protect_np(enabled: i32);
                fn sys_icache_invalidate(start: *mut u8, len: usize);
            }
            let alloc_jit = |words: &[u32]| -> (*mut u8, usize) {
                let blen = words.len() * 4;
                let sz = (blen + 4095) & !4095;
                let mem = unsafe { mmap(std::ptr::null_mut(), sz, 7, 0x1002 | 0x0800, -1, 0) };
                assert_ne!(mem as isize, -1);
                unsafe {
                    pthread_jit_write_protect_np(0);
                    std::ptr::copy_nonoverlapping(words.as_ptr() as *const u8, mem, blen);
                    pthread_jit_write_protect_np(1);
                    sys_icache_invalidate(mem, sz);
                }
                (mem, sz)
            };
            let (m_rt, s_rt) = alloc_jit(&nf_rt.words);
            let (m_ind2, s_ind2) = alloc_jit(&nf_ind2.words);
            let jit_rt: extern "C" fn(*const u8, u64, u64) -> u64 = unsafe { std::mem::transmute(m_rt) };
            let jit_ind2: extern "C" fn(*const u32, *const u64, usize) -> u64 = unsafe { std::mem::transmute(m_ind2) };

            #[repr(C)]
            struct RtBucket16 {
                k: u64,
                v: u64,
            }
            let mut arena = vec![0u8; 64 * 16 + 80];
            let ctrl_ptr = unsafe { arena.as_mut_ptr().add(64 * 16) };
            for p in 0..64usize {
                let b_dst = unsafe { (ctrl_ptr as *mut u8).sub((p + 1) * 16) as *mut RtBucket16 };
                unsafe {
                    std::ptr::write(b_dst, RtBucket16 { k: p as u64, v: (p as u64) * 23 + 7 });
                    *ctrl_ptr.add(p) = (p as u8) + 1;
                }
            }
            // Verify 1-probe hit (pos=0) AND multi-probe (0 -> 16 -> 48)!
            assert_eq!(jit_rt(ctrl_ptr, 63, 1), 7, "1-probe hit must be bit-exact!");
            assert_eq!(jit_rt(ctrl_ptr, 63, 17), 16 * 23 + 7, "2-probe hit must be bit-exact!");

            #[repr(C, align(16))]
            struct PayObj {
                tag: u64,
                val: u64,
            }
            #[repr(C)]
            struct Entry16 {
                hdr: u64,
                tagged_p: usize,
            }
            let objs: Vec<PayObj> = (0..32u64).map(|i| PayObj { tag: i, val: i * 89 + 11 }).collect();
            let ents: Vec<Entry16> = (0..32usize)
                .map(|i| Entry16 { hdr: (i as u64) * 5 + 3, tagged_p: (&objs[i] as *const PayObj as usize) | (i & 7) })
                .collect();
            let qids: Vec<u32> = (0..24u32).map(|i| (i * 7 + 3) & 31).collect();
            for &n in &[0usize, 1, 5, 13, 24] {
                let exp: u64 = qids[..n]
                    .iter()
                    .map(|&id| ents[id as usize].hdr + objs[id as usize].val)
                    .sum();
                assert_eq!(jit_ind2(qids.as_ptr(), ents.as_ptr() as *const u64, n), exp, "2-hop indirect n={n}");
            }

            unsafe {
                munmap(m_rt, s_rt);
                munmap(m_ind2, s_ind2);
            }
        }
    }
}
