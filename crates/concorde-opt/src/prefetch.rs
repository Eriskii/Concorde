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
//!      ring-interleaved Group Prefetching (`MLP = 1 -> 4..8`)**.
//!    - Provides exact ARM64 `PRFM`/`PRFUM` immediate-offset instruction encoding ([`encode_a64_prfm_imm`]).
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
//!    - Supports SSA byte-predicate extraction ([`extract_byte_set_from_ssa`]) and in-place 16B/32B SIMD DFA loop
//!      rewriting ([`rewrite_byte_scan_loops_to_simd_dfa_for_target`]).

use concorde_cpu::{FxMap, FxSet, Pool, shared_pool};

use crate::DisjointMut;
use crate::alloc_opt::SlabPinMeta;
use crate::attrs::FnAttrs;
use crate::ir::{
    AbiReg, BlockId, CallTarget, DomTree, FltBinOp, GlobalKind, ICmpOp, Inst, IntBinOp, OvfOp, Phi, SsaFn,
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
                let s = imm as i64;
                if let Ok(d) = i32::try_from(s)
                    && let Some(next_off) = off.checked_add(d)
                {
                    off = next_off;
                    ptr = lhs;
                } else {
                    break;
                }
            }
            Some(&Inst::IntBinImm { op: IntBinOp::Sub, lhs, imm, .. }) => {
                let s = imm as i64;
                if let Ok(d) = i32::try_from(s)
                    && let Some(next_off) = off.checked_sub(d)
                {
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
    let active = crate::pgo_profile::active_profile();
    estimate_branch_probs_with_profile(f, active.as_deref())
}

/// Estimates per-branch edge probabilities (`permille`, `0..=1000`) and block frequencies,
/// preferring real hardware-PMU PGO counts from `profile` whenever available and falling back
/// cleanly to static Wu-Larus / LLVM BPI heuristics where unprofiled.
pub fn estimate_branch_probs_with_profile(
    f: &SsaFn,
    profile: Option<&crate::pgo_profile::ProfileData>,
) -> BranchProbInfo {
    let active_names = if profile.is_some() {
        crate::pgo_profile::active_fn_names()
    } else {
        None
    };
    let names_ref: &[Box<str>] = active_names.as_deref().unwrap_or(&[]);
    estimate_branch_probs_with_profile_and_names(f, profile, names_ref, &[])
}

/// Like [`estimate_branch_probs_with_profile`], additionally passing module `fn_names` and
/// `imports` so plain macOS `sample` call-stack profiles (`CALLSITE_BB_UNKNOWN`) automatically
/// attribute hot/cold callsites onto `f`'s CFG and propagate branch probabilities through
/// dominator and post-dominator trees.
pub fn estimate_branch_probs_with_profile_and_names(
    f: &SsaFn,
    profile: Option<&crate::pgo_profile::ProfileData>,
    fn_names: &[Box<str>],
    imports: &[String],
) -> BranchProbInfo {
    let n = f.blocks.len();
    if n == 0 {
        return BranchProbInfo { cond_probs: Vec::new(), block_freq: Vec::new() };
    }
    if n == 1 {
        return BranchProbInfo { cond_probs: vec![None], block_freq: vec![1024] };
    }
    let fn_prof = profile.and_then(|p| p.func(&f.name));
    let inferred_prof = profile
        .filter(|_| fn_prof.is_some())
        .and_then(|p| p.infer_cfg_profile(f, fn_names, imports));

    // 1. Identify landing pads, cold/trap blocks, calls, atomic RMW/CAS,
    // and structural backedge targets in one O(B+I) pass.
    let mut is_cold = vec![false; n];
    let mut has_call = vec![false; n];
    let mut has_atomic_rmw = vec![false; n];
    let mut is_loop_hdr = vec![false; n];
    for (bi, b) in f.blocks.iter().enumerate() {
        if b.is_cold || matches!(b.term, Terminator::Trap | Terminator::Unreachable) {
            is_cold[bi] = true;
        }
        if matches!(b.term, Terminator::TailCall { .. }) {
            has_call[bi] = true;
        }
        for inst in &b.insts {
            match inst {
                Inst::Call(ci) => {
                    has_call[bi] = true;
                    if let Some(lp) = ci.lpad
                        && lp.index() < n
                    {
                        is_cold[lp.index()] = true;
                    }
                }
                Inst::AtomicCas { .. } | Inst::AtomicRmw { .. } => {
                    has_atomic_rmw[bi] = true;
                }
                _ => {}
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
        let pgo_prob = if t_cold == e_cold && fn_prof.is_some() {
            profile
                .and_then(|p| p.branch_prob_permille(&f.name, bi as u32, ti as u32, ei as u32))
                .or_else(|| {
                    inferred_prof
                        .as_ref()
                        .and_then(|inf| inf.cond_then_probs.get(bi).copied().flatten())
                })
        } else {
            None
        };
        let then_prob: u16 = if t_cold != e_cold {
            // Rule 1: Cold / Trap / Unreachable / Lpad -> 1% vs 99%.
            if t_cold { 10 } else { 990 }
        } else if let Some(p) = pgo_prob {
            // P2-1 AutoFDO: Real measured branch probability overrides static Wu-Larus guesses!
            p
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
                let neg_sentinel_slow_loop = matches!(
                    cmp_info,
                    Some((ICmpOp::SLt, _, _, Some(0))) if t_enter && !e_enter
                ) || matches!(
                    cmp_info,
                    Some((ICmpOp::SGe, _, _, Some(0))) if e_enter && !t_enter
                );
                if neg_sentinel_slow_loop {
                    // Rule 3b (Wave 125): Signed negative sentinel entering a slow-path inner loop
                    // (`if sym <s 0 { while sym <s 0 { ... } }`, e.g. Huffman fast-table miss / UTF-8 non-ASCII)
                    // is a rare fallback (15%), NOT a 90% counted loop-entry guard (`n >s 0` / `i < len`)!
                    if t_enter { 150 } else { 850 }
                } else if t_enter != e_enter {
                    // Rule 3: 2-hop loop-entry guard (`if len == 0 { ret } else { preheader -> loop }`) -> 90% vs 10%.
                    if t_enter { 900 } else { 100 }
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
                        // Rule 4: Pointer non-null check (`ptr != 0` = 85%, `ptr == 0` = 15%) outranks CallHeuristic
                        // so `if let Some(p) = ptr { hot_call(p) } else { return None }` keeps non-null as fallthrough!
                        if op == ICmpOp::Ne { 850 } else { 150 }
                    } else if rhs_k == Some(0) && matches!(op, ICmpOp::SLt | ICmpOp::SLe | ICmpOp::SGt | ICmpOp::SGe) {
                        // Rule 5: Signed negative error sentinel (`x <s 0` = 15%, `x >=s 0` = 85%).
                        match op {
                            ICmpOp::SLt | ICmpOp::SLe => 150,
                            ICmpOp::SGt | ICmpOp::SGe => 850,
                            _ => 500,
                        }
                    } else if has_atomic_rmw[ti] != has_atomic_rmw[ei] {
                        // Rule 5b (Wave 130): Plain non-atomic fast path vs atomic CAS/RMW
                        // slow path (e.g. `rustc_data_structures::sync::Lock` single-threaded
                        // `strb` vs parallel `casab`/`caslb`) -> 85% vs 15%!
                        if has_atomic_rmw[ti] { 150 } else { 850 }
                    } else if has_call[ti] != has_call[ei] {
                        // Rule 6: Call-free fast path vs Call/TailCall slow path -> 82% vs 18% (< 20%!).
                        if has_call[ti] { 180 } else { 820 }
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
                } else if has_call[ti] != has_call[ei] {
                    // Rule 6 (non-ICmp `BrIf`): Call-free fast path vs Call/TailCall slow path -> 82% vs 18%.
                    if has_call[ti] { 180 } else { 820 }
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
                let mut pgo_hot_sum = 0u64;
                let mut any_pgo_arm = false;
                let arm_pgo_w = |ti: usize| -> u64 {
                    if is_cold[ti] {
                        return 0;
                    }
                    let explicit = fn_prof.and_then(|fp| fp.block_count(ti as u32)).unwrap_or(0);
                    let inferred = inferred_prof
                        .as_ref()
                        .and_then(|inf| inf.block_weights.get(ti).copied())
                        .unwrap_or(0);
                    explicit.max(inferred)
                };
                if default.index() < n && rpo_pos[default.index()] > u_pos {
                    let di = default.index();
                    if is_cold[di] {
                        cold_cnt += 1;
                    } else {
                        hot_cnt += 1;
                        let w = arm_pgo_w(di);
                        any_pgo_arm |= w > 0;
                        pgo_hot_sum = pgo_hot_sum.saturating_add(w.max(1));
                    }
                }
                for &(_, tb) in cases {
                    let ti = tb.index();
                    if ti < n && rpo_pos[ti] > u_pos {
                        if is_cold[ti] {
                            cold_cnt += 1;
                        } else {
                            hot_cnt += 1;
                            let w = arm_pgo_w(ti);
                            any_pgo_arm |= w > 0;
                            pgo_hot_sum = pgo_hot_sum.saturating_add(w.max(1));
                        }
                    }
                }
                let cold_share = if cold_cnt > 0 { (fu / 100).max(1) } else { 0 };
                let rem = fu.saturating_sub(cold_share.saturating_mul(cold_cnt));
                let hot_share = if hot_cnt > 0 { (rem / hot_cnt).max(1) } else { 0 };
                let add_sw = |dag: &mut [u32], tb: BlockId| {
                    let ti = tb.index();
                    if ti < n && rpo_pos[ti] > u_pos {
                        let s = if is_cold[ti] {
                            cold_share
                        } else if any_pgo_arm && pgo_hot_sum > 0 {
                            let w = arm_pgo_w(ti).max(1);
                            ((u64::from(rem) * w) / pgo_hot_sum).max(1) as u32
                        } else {
                            hot_share
                        };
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

    // P2-1 AutoFDO: When measured per-block sample counts (or call-stack-inferred block weights)
    // exist for `f`, normalize them onto the same `entry = 1024` scale for non-cold blocks.
    if let Some(fp) = fn_prof {
        let entry_raw = fp
            .block_count(0)
            .filter(|&c| c > 0)
            .or_else(|| {
                let e = fp.entry_count.max(fp.total_samples);
                (e > 0).then_some(e)
            });
        if let Some(entry_c) = entry_raw {
            if !fp.block_counts.is_empty() {
                for &(bb, cnt) in &fp.block_counts {
                    let bi = bb as usize;
                    if bi < n && (!is_cold[bi] || bi == 0) {
                        let scaled = ((cnt as u128 * 1024) / entry_c as u128)
                            .clamp(1, 1 << 24) as u32;
                        block_freq[bi] = scaled;
                    }
                }
            } else if let Some(ref inf) = inferred_prof {
                for (bi, &cnt) in inf.block_weights.iter().enumerate().take(n) {
                    if cnt > 0 && (!is_cold[bi] || bi == 0) {
                        let scaled = ((cnt as u128 * 1024) / entry_c as u128)
                            .clamp(1, 1 << 24) as u32;
                        block_freq[bi] = scaled;
                    }
                }
            }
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
            } else if phi.ty == Ty::I64 && (!is_outer_tree_only || lp.latches.len() == 1) {
                // Check `hashbrown` SwissTable `ProbeSeq` (including outer probe loops wrapping an inner BitMask
                // match loop, as in real `hashbrown::raw::RawTableInner::find_inner`!):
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
            if is_outer_tree_only && chain_phis.is_empty() && probe_phis.is_empty() {
                break;
            }
            let b = &f.blocks[bb.index()];
            let bb_in_child_loop = is_outer_tree_only && b.loop_depth > f.blocks[lp.header.index()].loop_depth;
            for (ii, inst) in b.insts.iter().enumerate() {
                // Pattern 5: `hashbrown` SwissTable `RawTableGroup` (`VecLoad` or `Load`/`LoadIdx` of
                // `ctrl_base + pos_phi`, including ARM64 NEON `uint8x8_t` `Ty::F64` AND outer probe loops
                // wrapping an inner BitMask match loop!).
                if !bb_in_child_loop && cfg.enable_raw_table_group && cfg.enable_indirect && !probe_phis.is_empty() {
                    let ctrl_ptr_opt = match *inst {
                        Inst::VecLoad { ptr, off: 0, .. } => Some((ptr, None)),
                        Inst::Load { ty: Ty::I64 | Ty::F64 | Ty::V128, ptr, off: 0, .. } => Some((ptr, None)),
                        Inst::LoadIdx { ty: Ty::I64 | Ty::F64 | Ty::V128, base, idx, scale: 0, .. } => {
                            Some((base, Some(idx)))
                        }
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
                                                // Real `hashbrown` BitMask bucket index: `(pos_cand + bit_idx) & mask`!
                                                let unmasked = match defs.inst(f, r) {
                                                    Some(&Inst::IntBin { op: IntBinOp::And, lhs, rhs, .. }) => {
                                                        if lhs == bucket_mask || se.outside(lhs) {
                                                            peel_casts(f, &defs, rhs).0
                                                        } else {
                                                            peel_casts(f, &defs, lhs).0
                                                        }
                                                    }
                                                    Some(&Inst::IntBinImm { op: IntBinOp::And, lhs, .. }) => {
                                                        peel_casts(f, &defs, lhs).0
                                                    }
                                                    _ => r,
                                                };
                                                if let Some(&Inst::IntBin { op: IntBinOp::Add, lhs, rhs, .. }) =
                                                    defs.inst(f, unmasked)
                                                    && (peel_casts(f, &defs, lhs).0 == pos_cand
                                                        || peel_casts(f, &defs, rhs).0 == pos_cand)
                                                {
                                                    return Some(false);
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
    let is_arm64 = matches!(cfg.target, PrefetchTarget::Arm64Apple | PrefetchTarget::Arm64Generic);
    let mut aligned_make = |ptr: Val, off: i32, access: PrefetchAccess, loc: PrefetchLocality| {
        // On ARM64, align unencodable offsets (e.g. `0x58c` -> `0x580`) down to the same 64B
        // cache line so `prfm` encodes as a single instruction with zero scratch-reg materialization.
        let eff_off = if is_arm64 && encode_a64_prfm_imm(0, off, 0).is_none() {
            let cl_off = off & !63;
            if encode_a64_prfm_imm(0, cl_off, 0).is_some() { cl_off } else { off }
        } else {
            off
        };
        make_prefetch(ptr, eff_off, access, loc)
    };
    let group = rewrite_group_prefetch_loop_with_ctx(f, cfg, 4, &ctx, &report, &mut aligned_make);
    let tier1 = if group.loops_rewritten == 0 {
        inject_prefetches_with_ctx(f, cfg, &ctx, report, &mut aligned_make)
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
    if let Some(prof) = crate::pgo_profile::active_profile() {
        if !prof.is_sample_based() && prof.is_cold_func(&f.name) {
            return SsaPrefetchPassStats::default();
        }
        let strong_hot = prof.is_hot_func(&f.name)
            && (!prof.is_sample_based() || prof.self_samples(&f.name) >= 4);
        if strong_hot {
            let mut hot_cfg = *cfg;
            hot_cfg.max_loop_insts = cfg.max_loop_insts.saturating_mul(3) / 2;
            return emit_ssa_prefetches_for_fn(f, &hot_cfg, attrs, make_prefetch);
        }
    }
    emit_ssa_prefetches_for_fn(f, cfg, attrs, make_prefetch)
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
    let active_pgo = crate::pgo_profile::active_profile();
    analyze_context_pinning_with_slab_and_profile(
        pool,
        fns,
        extra_exports,
        extra_addr_taken,
        regs,
        slab_meta,
        active_pgo.as_deref(),
    )
}

#[allow(clippy::too_many_arguments)]
fn analyze_context_pinning_with_slab_and_profile(
    pool: Option<&Pool>,
    fns: &[Option<SsaFn>],
    extra_exports: &[u32],
    extra_addr_taken: &[u32],
    regs: &[PinnedAbiReg],
    slab_meta: Option<SlabPinMeta>,
    pgo_ref: Option<&crate::pgo_profile::ProfileData>,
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

    let has_pgo = pgo_ref.is_some();
    let mut ctx_params: Vec<[Option<Val>; CTX_PARAM_SLOTS]> = vec![[None; CTX_PARAM_SLOTS]; n];
    let mut fn_has_calls = vec![false; n];
    let mut fn_ctx_live_across_call = vec![0u8; n]; // bitmask: bit `s` = `ctx_params[fid][s]` live across a Call!
    let mut fn_is_cold_vec = vec![false; n];
    let mut fn_is_tiny_vec = vec![false; n];
    let mut fn_pgo_heat = vec![0u32; n];
    let mut chunk_out: Vec<ChunkScan> = (0..n_chunks).map(|_| ChunkScan::default()).collect();

    {
        let raw_gforb = DisjointMut::new(&mut global_forbidden);
        let raw_forb = DisjointMut::new(&mut forbidden);
        let raw_ctx = DisjointMut::new(&mut ctx_params);
        let raw_calls = DisjointMut::new(&mut fn_has_calls);
        let raw_live = DisjointMut::new(&mut fn_ctx_live_across_call);
        let raw_cold = DisjointMut::new(&mut fn_is_cold_vec);
        let raw_tiny = DisjointMut::new(&mut fn_is_tiny_vec);
        let raw_heat = DisjointMut::new(&mut fn_pgo_heat);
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
                if let Some(prof) = pgo_ref {
                    let h = prof.heat_score(&f.name).min(u64::from(u32::MAX)) as u32;
                    if h > 0 {
                        // SAFETY: exclusive ownership of `fid`.
                        unsafe { *raw_heat.get_mut(fid) = h };
                    }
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
    // and process highest-value components first. Under active PGO, rank components covering hot profiled
    // `rustc` functions strictly first so the real hottest clusters (`TyCtxt`/`EvalCtxt`/`Session`) win `x28`..`x26`!
    let mut scored_comps: Vec<((u64, usize, usize, u32), Vec<(u32, u8)>)> = raw_comps
        .into_iter()
        .map(|c| {
            let ptr_cnt =
                c.iter().filter(|&&(fid, s)| node_is_ptr[CTX_PARAM_SLOTS * fid as usize + s as usize]).count();
            let pgo_sum: u64 = if has_pgo {
                c.iter().map(|&(fid, _)| u64::from(fn_pgo_heat[fid as usize])).sum()
            } else {
                0
            };
            // Weight `Ty::Ptr` 4× over plain `Ty::I64` so real context pointers (`TyCtxt`/`Session`) always win
            // over incidental `u64` pass-through arguments!
            let w = ptr_cnt * 4 + (c.len() - ptr_cnt);
            ((pgo_sum, w, c.len(), u32::MAX - c[0].0), c)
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
                            let pgo_prefer = has_pgo && fn_pgo_heat[gi] > fn_pgo_heat[ci];
                            let pgo_forbid = has_pgo && fn_pgo_heat[ci] > fn_pgo_heat[gi];
                            let prefer_evict_caller = !e.is_tail
                                && e.caller != g
                                && !pgo_forbid
                                && (pgo_prefer
                                    || (fn_is_cold_vec[ci] && !fn_is_cold_vec[gi])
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
        let mut pgo_savings = 0u64;
        let mut pgo_boundary_cost = 0u64;

        for (&g, &sv) in members.iter().zip(member_slots.iter()) {
            let gi = g as usize;
            if fn_has_calls[gi] {
                pinned_with_calls += 1;
                if (fn_ctx_live_across_call[gi] & (1u8 << sv)) != 0 {
                    pinned_ctx_live += 1;
                    if has_pgo {
                        pgo_savings = pgo_savings.saturating_add(u64::from(fn_pgo_heat[gi]).saturating_mul(2));
                    }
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
                    if has_pgo {
                        let ew = u64::from(fn_pgo_heat[ci]).saturating_mul(if e.in_loop { 3 } else { 1 });
                        pgo_savings = pgo_savings.saturating_add(ew);
                    }
                    if su != sv {
                        cross_slot_edges += 1;
                    }
                } else if let Some(arg) = e.args[sv as usize] {
                    if broot_stamp[ci] != broot_gen {
                        broot_stamp[ci] = broot_gen;
                        boundary_roots_buf.push(e.caller);
                        if has_pgo {
                            pgo_boundary_cost =
                                pgo_boundary_cost.saturating_add(u64::from(fn_pgo_heat[ci]).saturating_mul(2));
                        }
                    }
                    if !fn_is_cold_vec[ci] {
                        hot_boundary_sites += 1;
                        if e.in_loop {
                            loop_hot_boundary_sites += 1;
                        }
                    }
                    if has_pgo {
                        let sw = u64::from(fn_pgo_heat[ci]).saturating_mul(if e.in_loop { 3 } else { 1 });
                        pgo_boundary_cost = pgo_boundary_cost.saturating_add(sw);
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
        //   - Under active PGO, reject clusters that hurt PGO-hot boundary roots (`pgo_boundary_cost > pgo_savings`)
        //     while admitting clusters whose internal PGO savings decisively exceed boundary cost!
        let boundary_sites = boundary_sites_buf.len();
        let hot_boundary_roots = boundary_roots_buf.iter().filter(|&&r| !fn_is_cold_vec[r as usize]).count();
        let cold_boundary_roots = boundary_roots_buf.len() - hot_boundary_roots;
        let gross_savings = pt_edges + hot_pt_edges + 3 * loop_pt_edges + 2 * pinned_with_calls + pinned_ctx_live;
        let setup_cost = hot_boundary_sites + 2 * loop_hot_boundary_sites + 2 * hot_boundary_roots + cold_boundary_roots;
        let pgo_veto = has_pgo && pgo_boundary_cost > 0 && pgo_savings <= pgo_boundary_cost;
        let pgo_boost = has_pgo && pgo_savings >= 16 && pgo_savings >= pgo_boundary_cost.saturating_mul(2);
        if pt_edges == 0 || pgo_veto || (!pgo_boost && gross_savings <= setup_cost) {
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
            &fn_pgo_heat,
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
#[derive(Clone, Debug, Default)]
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
    fn_pgo_heat: &[u32],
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
    let mut eligible_cnt: FxMap<GlobalKind, (usize, usize, usize, u64)> = FxMap::default();
    for &(fid, gk, cnt, lcnt) in global_uses_flat {
        global_uses.entry(gk).or_default().push((fid, cnt, lcnt));
        let fi = fid as usize;
        if !global_forbidden[fi] && !fn_is_cold[fi] {
            let e = eligible_cnt.entry(gk).or_default();
            e.0 += 1;
            e.1 += cnt as usize;
            e.2 += lcnt as usize;
            let h = u64::from(fn_pgo_heat.get(fi).copied().unwrap_or(0));
            if h > 0 {
                let uses_w = u64::from(cnt).saturating_add(u64::from(lcnt).saturating_mul(3));
                e.3 = e.3.saturating_add(h.saturating_mul(uses_w));
            }
        }
    }

    // Rank top 64 hottest candidate globals:
    //   - Tier 2 (`8×` weight): `I-07` MT-TLS slab bank (`SlabPinMeta::tls_bank_tlv`) ALWAYS gets FIRST pick of
    //     spare `x26`/`r13` ahead of every other global (eliminating Darwin ARM64 `__tlv_get_addr` calls!).
    //   - Tier 1 (`4×` weight): `I-07` `SlabState` (`SlabPinMeta::state_data_off`) gets first pick in ST slab mode.
    //   - Tier 0 (`2×` for other `Tls`, `1×` + `3×` loop-body bonus for `Data`/`Rodata`): under active PGO,
    //     prioritize globals weighted by real PGO heat (e.g. `rustc_span::SESSION_GLOBALS` TLS!).
    let slab_tls_kind = slab_meta.and_then(|m| m.tls_bank_tlv).map(GlobalKind::Tls);
    let slab_state_kind = slab_meta.map(|m| GlobalKind::Data(m.state_data_off));

    let mut ranked: Vec<(GlobalKind, Vec<(u32, u32, u32)>, (u8, u64, usize))> = global_uses
        .into_iter()
        .filter_map(|(gk, list)| {
            let &(elig_fns, tot, loop_tot, pgo_heat) = eligible_cnt.get(&gk)?;
            if elig_fns < 2 {
                return None;
            }
            let is_slab_tls = slab_tls_kind == Some(gk);
            let is_slab_state = slab_state_kind == Some(gk);
            let eff_tot = tot + loop_tot * 3;
            let (tier, pgo_w, weight) = if is_slab_tls {
                (2u8, pgo_heat.saturating_mul(8), eff_tot * 8)
            } else if is_slab_state {
                (1u8, pgo_heat.saturating_mul(4), eff_tot * 4)
            } else if matches!(gk, GlobalKind::Tls(_)) {
                (0u8, pgo_heat.saturating_mul(2), eff_tot * 2)
            } else {
                (0u8, pgo_heat, eff_tot)
            };
            let min_ok = tot >= 3 || (tot >= 2 && (matches!(gk, GlobalKind::Tls(_)) || is_slab_state || loop_tot > 0));
            min_ok.then_some((gk, list, (tier, pgo_w, weight)))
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


// ========================================================================================================
// COMPREHENSIVE UNIT + LIVE APPLE SILICON JIT TEST SUITE
// ========================================================================================================


#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::CallInfo;

    fn analyze_fn(f: &SsaFn, cfg: &PrefetchConfig, attrs: Option<&[FnAttrs]>) -> FnPrefetchReport {
        match PrefetchAnalysisCtx::build(f) {
            Some(ctx) => analyze_fn_with_ctx(f, cfg, attrs, &ctx),
            None => FnPrefetchReport { plans: Vec::new(), group_candidates: Vec::new(), stats: PrefetchStats::default() },
        }
    }

    fn run_ssa_prefetch_pass(f: &mut SsaFn, cfg: &PrefetchConfig, attrs: Option<&[FnAttrs]>) -> SsaPrefetchPassStats {
        emit_ssa_prefetches_for_fn(f, cfg, attrs, |ptr, off, access, locality| {
            Some(Inst::Prefetch { ptr, off, write: matches!(access, PrefetchAccess::Write), locality: locality.as_u8() })
        })
    }

    fn rewrite_group_prefetch_loop<F>(
        f: &mut SsaFn,
        cfg: &PrefetchConfig,
        make_prefetch: F,
    ) -> GroupRewriteStats
    where
        F: FnMut(Val, i32, PrefetchAccess, PrefetchLocality) -> Option<Inst>,
    {
        let Some(ctx) = PrefetchAnalysisCtx::build(f) else { return GroupRewriteStats::default(); };
        let report = analyze_fn_with_ctx(f, cfg, None, &ctx);
        rewrite_group_prefetch_loop_with_ctx(f, cfg, 4, &ctx, &report, make_prefetch)
    }

    fn rewrite_byte_scan_loops_to_simd_dfa(f: &mut SsaFn) -> SimdDfaPassStats {
        rewrite_byte_scan_loops_to_simd_dfa_for_target(f, true)
    }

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

    #[test]
    fn i10_wave128_real_hashbrown_nested_bitmask_loop_f64_ctrl_and_masked_bucket_jit() {
        // Exact real ARM64 `hashbrown-0.17.2` `RawTableInner::find_inner` SSA shape:
        //   - Outer probe loop (`b_probe -> b_mask -> b_empty -> b_latch -> b_probe`, depth 2, stride += 8)
        //   - Inner BitMask match loop (`b_mask -> b_match -> b_mask`, depth 3)
        //   - `LoadIdx { ty: Ty::F64 }` (`uint8x8_t` NEON ctrl load) + `(pos + bit_idx) & mask` reverse bucket
        //     `ctrl_base - (idx << 4) - 16` (`IntBinOp::Sub` constant offset!).
        // Must detect `RawTableGroup` with `bucket_base = Some((ctrl_base, -16))`, `bucket_off = -16`,
        // `bucket_in_ctrl_block = false`, emit `1` header PRFM + `2` latch PRFMs, and run bit-exact on M5 `MAP_JIT`!
        let mut f = SsaFn::new(128, "_real_hashbrown_nested_find".into());
        let b0 = f.new_block();
        let b_probe = f.new_block();
        let b_mask = f.new_block();
        let b_match = f.new_block();
        let b_empty = f.new_block();
        let b_latch = f.new_block();
        let b_hit = f.new_block();
        let b_miss = f.new_block();
        f.blocks[b_probe.index()].loop_depth = 1;
        f.blocks[b_mask.index()].loop_depth = 2;
        f.blocks[b_match.index()].loop_depth = 2;
        f.blocks[b_empty.index()].loop_depth = 1;
        f.blocks[b_latch.index()].loop_depth = 1;

        let ctrl = f.new_val(Ty::Ptr);
        let mask = f.new_val(Ty::I64);
        let want_k = f.new_val(Ty::I64);
        let z0 = f.new_val(Ty::I64);
        let ctrl_i = f.new_val(Ty::I64);
        let pos = f.new_val(Ty::I64);
        let stride = f.new_val(Ty::I64);
        let ctrl_f64 = f.new_val(Ty::F64);
        let ctrl_u64 = f.new_val(Ty::I64);
        let init_m = f.new_val(Ty::I64);
        let bm = f.new_val(Ty::I64);
        let bm_m1 = f.new_val(Ty::I64);
        let bm_next = f.new_val(Ty::I64);
        let bit_idx = f.new_val(Ty::I64);
        let sum_idx = f.new_val(Ty::I64);
        let masked_idx = f.new_val(Ty::I64);
        let off_shl = f.new_val(Ty::I64);
        let b_sub = f.new_val(Ty::I64);
        let b_sub16 = f.new_val(Ty::I64);
        let b_ptr = f.new_val(Ty::Ptr);
        let k_val = f.new_val(Ty::I64);
        let v_val = f.new_val(Ty::I64);
        let stride_n = f.new_val(Ty::I64);
        let pos_sum = f.new_val(Ty::I64);
        let pos_n = f.new_val(Ty::I64);
        let miss_v = f.new_val(Ty::I64);

        f.params.extend([
            (AbiReg::Gpr(0), Ty::Ptr, ctrl),
            (AbiReg::Gpr(1), Ty::I64, mask),
            (AbiReg::Gpr(2), Ty::I64, want_k),
        ]);
        f.blocks[b0.index()].insts.extend([
            Inst::Param { dst: ctrl, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: mask, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: want_k, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
            Inst::Bitcast { dst: ctrl_i, dst_ty: Ty::I64, src: ctrl },
        ]);
        f.blocks[b0.index()].term = Terminator::Jump(b_probe);

        f.blocks[b_probe.index()].phis.extend([
            Phi { dst: pos, ty: Ty::I64, args: vec![(b0, z0), (b_latch, pos_n)] },
            Phi { dst: stride, ty: Ty::I64, args: vec![(b0, z0), (b_latch, stride_n)] },
        ]);
        f.blocks[b_probe.index()].insts.extend([
            Inst::LoadIdx { dst: ctrl_f64, ty: Ty::F64, base: ctrl, idx: pos, scale: 0 },
            Inst::Bitcast { dst: ctrl_u64, dst_ty: Ty::I64, src: ctrl_f64 },
            Inst::IntBinImm { dst: init_m, ty: Ty::I64, op: IntBinOp::And, lhs: ctrl_u64, imm: 3 },
        ]);
        f.blocks[b_probe.index()].term = Terminator::Jump(b_mask);

        f.blocks[b_mask.index()].phis.push(Phi { dst: bm, ty: Ty::I64, args: vec![(b_probe, init_m), (b_match, bm_next)] });
        f.blocks[b_mask.index()].term =
            Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: bm, imm: 0, then_bb: b_empty, else_bb: b_match };

        f.blocks[b_match.index()].insts.extend([
            Inst::IntBinImm { dst: bm_m1, ty: Ty::I64, op: IntBinOp::Sub, lhs: bm, imm: 1 },
            Inst::IntBin { dst: bm_next, ty: Ty::I64, op: IntBinOp::And, lhs: bm, rhs: bm_m1 },
            Inst::IntBinImm { dst: bit_idx, ty: Ty::I64, op: IntBinOp::And, lhs: bm_m1, imm: 1 },
            Inst::IntBin { dst: sum_idx, ty: Ty::I64, op: IntBinOp::Add, lhs: pos, rhs: bit_idx },
            Inst::IntBin { dst: masked_idx, ty: Ty::I64, op: IntBinOp::And, lhs: sum_idx, rhs: mask },
            Inst::IntBinImm { dst: off_shl, ty: Ty::I64, op: IntBinOp::Shl, lhs: masked_idx, imm: 4 },
            Inst::IntBin { dst: b_sub, ty: Ty::I64, op: IntBinOp::Sub, lhs: ctrl_i, rhs: off_shl },
            Inst::IntBinImm { dst: b_sub16, ty: Ty::I64, op: IntBinOp::Sub, lhs: b_sub, imm: 16 },
            Inst::Bitcast { dst: b_ptr, dst_ty: Ty::Ptr, src: b_sub16 },
            Inst::Load { dst: k_val, ty: Ty::I64, ptr: b_ptr, off: 0 },
        ]);
        f.blocks[b_match.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Eq, lhs: k_val, rhs: want_k, then_bb: b_hit, else_bb: b_mask };

        f.blocks[b_empty.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: ctrl_u64,
            imm: 0,
            then_bb: b_miss,
            else_bb: b_latch,
        };

        f.blocks[b_latch.index()].insts.extend([
            Inst::IntBinImm { dst: stride_n, ty: Ty::I64, op: IntBinOp::Add, lhs: stride, imm: 8 },
            Inst::IntBin { dst: pos_sum, ty: Ty::I64, op: IntBinOp::Add, lhs: pos, rhs: stride_n },
            Inst::IntBin { dst: pos_n, ty: Ty::I64, op: IntBinOp::And, lhs: pos_sum, rhs: mask },
        ]);
        f.blocks[b_latch.index()].term = Terminator::Jump(b_probe);

        f.blocks[b_hit.index()].insts.push(Inst::Load { dst: v_val, ty: Ty::I64, ptr: b_ptr, off: 8 });
        f.blocks[b_hit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, v_val)]);

        f.blocks[b_miss.index()].insts.push(Inst::Const { dst: miss_v, ty: Ty::I64, val: u64::MAX });
        f.blocks[b_miss.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, miss_v)]);
        f.verify().expect("real hashbrown nested SSA valid");

        let cfg = PrefetchConfig::for_target(PrefetchTarget::Arm64Apple)
            .with_min_ring_body_insts(256)
            .with_raw_table_group(true);
        let rep = analyze_fn(&f, &cfg, None);
        assert_eq!(rep.plans.len(), 1, "outer probe loop wrapping inner BitMask loop MUST produce 1 plan!");
        assert!(
            matches!(
                rep.plans[0].candidates[0].kind,
                PrefetchKind::RawTableGroup {
                    group_width: 8,
                    step_pre_inc: true,
                    bucket_base: Some((_, -16)),
                    bucket_off: -16,
                    bucket_in_ctrl_block: false,
                    ..
                }
            ),
            "expected RawTableGroup with F64 ctrl + masked reverse bucket (-16, off=-16), got {:?}",
            rep.plans[0].candidates[0].kind
        );

        let st = run_ssa_prefetch_pass(&mut f, &cfg, None);
        assert_eq!(st.tier1.injected_address_chains, 1);
        f.verify().expect("prefetched real hashbrown nested SSA valid");
        let hdr_pfs = f.blocks[b_probe.index()].insts.iter().filter(|i| matches!(i, Inst::Prefetch { .. })).count();
        let latch_pfs = f.blocks[b_latch.index()].insts.iter().filter(|i| matches!(i, Inst::Prefetch { .. })).count();
        assert_eq!(hdr_pfs, 1, "probe header must hold ONLY 1st-probe parallel bucket PRFM");
        assert_eq!(latch_pfs, 2, "probe latch must hold probe #2+ lookahead (next ctrl + next bucket) PRFMs");

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let nf = crate::emit_a64::compile_fn(&f).expect("compile real hashbrown nested");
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
            let jit: extern "C" fn(*const u8, u64, u64) -> u64 = unsafe { std::mem::transmute(mem) };
            #[repr(C)]
            struct B16 {
                k: u64,
                v: u64,
            }
            let mut arena = vec![0u8; 64 * 16 + 80];
            let ctrl_ptr = unsafe { arena.as_mut_ptr().add(64 * 16) };
            // Populate pos=0 (ctrl=1 -> checks bit_idx=0 -> bucket 0), pos=8 (ctrl=3 -> checks buckets 9, 8), pos=24 (ctrl=0 -> miss).
            for p in 0..64usize {
                let dst = unsafe { (ctrl_ptr as *mut u8).sub((p + 1) * 16) as *mut B16 };
                unsafe { std::ptr::write(dst, B16 { k: (p as u64) + 100, v: (p as u64) * 19 + 5 }) };
            }
            unsafe {
                *(ctrl_ptr.add(0) as *mut u64) = 1;
                *(ctrl_ptr.add(8) as *mut u64) = 3;
                *(ctrl_ptr.add(24) as *mut u64) = 0;
            }
            assert_eq!(jit(ctrl_ptr, 63, 100), 5, "1-probe hit (pos=0, bucket=0)");
            assert_eq!(jit(ctrl_ptr, 63, 109), 9 * 19 + 5, "2-probe hit (pos=8, bit_idx=1 -> bucket=9)");
            assert_eq!(jit(ctrl_ptr, 63, 108), 8 * 19 + 5, "2-probe hit (pos=8, bit_idx=0 -> bucket=8)");
            assert_eq!(jit(ctrl_ptr, 63, 999), u64::MAX, "3-probe miss (pos=24 -> empty)");
            unsafe { munmap(mem, sz) };
        }
    }

    #[test]
    fn wave131_prefetch_arm64_cache_line_aligns_unaligned_offset_exr_regression() {
        // Exact Cohort 48 `exr::meta::MetaData::validate` loop shape:
        // pointer stride = 0x590 (1424B), byte load at unaligned offset 0x58c (1420B).
        // `emit_ssa_prefetches_for_fn` must cache-line align 0x58c -> 0x580 so ARM64 emits
        // a direct 1-insn `prfm` with zero `x16` scratch materialization!
        let mut f = SsaFn::new(0, "exr_meta_validate_shape".into());
        let p_base = f.new_val(Ty::Ptr);
        let p_end = f.new_val(Ty::Ptr);
        f.params.extend([
            (AbiReg::Gpr(0), Ty::Ptr, p_base),
            (AbiReg::Gpr(1), Ty::Ptr, p_end),
        ]);
        let b_pre = f.new_block();
        let b_hdr = f.new_block();
        let b_next = f.new_block();
        let b_err = f.new_block();
        let b_ok = f.new_block();
        f.blocks[b_hdr.index()].loop_depth = 1;
        f.blocks[b_next.index()].loop_depth = 1;

        let c0 = f.new_val(Ty::I64);
        let c1 = f.new_val(Ty::I64);
        f.blocks[b_pre.index()].insts.extend([
            Inst::Param { dst: p_base, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p_end, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
            Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
        ]);
        f.blocks[b_pre.index()].term = Terminator::Jump(b_hdr);

        let cur = f.new_val(Ty::Ptr);
        let next_ptr = f.new_val(Ty::Ptr);
        let deep_flag = f.new_val(Ty::I8);
        f.blocks[b_hdr.index()].phis.push(Phi {
            dst: cur,
            ty: Ty::Ptr,
            args: vec![(b_pre, p_base), (b_next, next_ptr)],
        });
        f.blocks[b_hdr.index()].insts.push(Inst::Load {
            dst: deep_flag,
            ty: Ty::I8,
            ptr: cur,
            off: 0x58c,
        });
        f.blocks[b_hdr.index()].term = Terminator::BrICmpImm {
            ty: Ty::I8,
            op: ICmpOp::Ne,
            lhs: deep_flag,
            imm: 0,
            then_bb: b_err,
            else_bb: b_next,
        };
        f.blocks[b_next.index()].insts.push(Inst::IntBinImm {
            dst: next_ptr,
            ty: Ty::Ptr,
            op: IntBinOp::Add,
            lhs: cur,
            imm: 0x590,
        });
        f.blocks[b_next.index()].term = Terminator::BrICmp {
            ty: Ty::Ptr,
            op: ICmpOp::Ne,
            lhs: next_ptr,
            rhs: p_end,
            then_bb: b_hdr,
            else_bb: b_ok,
        };
        f.blocks[b_err.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c1)]);
        f.blocks[b_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c0)]);
        f.verify().unwrap();

        let cfg = PrefetchConfig::for_target(PrefetchTarget::Arm64Apple);
        let st = run_ssa_prefetch_pass(&mut f, &cfg, None);
        assert!(st.tier1.injected_address_chains >= 1, "expected LargeStride prefetch on 0x590 stride");
        f.verify().unwrap();

        let pf_offs: Vec<i32> = f
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter_map(|i| match *i {
                Inst::Prefetch { off, .. } => Some(off),
                _ => None,
            })
            .collect();
        assert!(!pf_offs.is_empty(), "must emit Inst::Prefetch");
        for off in &pf_offs {
            assert_eq!(*off & 63, 0, "ARM64 prefetch offset 0x{off:x} must be 64B cache-line aligned");
            assert!(
                encode_a64_prfm_imm(0, *off, 0).is_some(),
                "aligned offset 0x{off:x} must encode in 1 direct ARM64 prfm instruction"
            );
        }

        // Compile through real ARM64 backend and verify direct `prfm` encoding!
        let nf = crate::emit_a64::compile_fn(&f).expect("emit_a64 must compile cleanly");
        let has_direct_prfm = nf.words.iter().any(|&w| (w & 0xFFC0_0000) == 0xF980_0000);
        assert!(has_direct_prfm, "ARM64 codegen must emit direct 1-insn PRFM: {:08x?}", nf.words);
    }

    #[test]
    fn wave134_pgo_guided_i02_cluster_priority_picks_hot_rustc_cluster_over_larger_cold_cluster() {
        use crate::ir::{AbiReg, CallInfo, CallTarget, Inst, Terminator, Ty};
        use crate::pgo_profile::{FuncProfile, ProfileData};

        // Shared exported `BoundaryRoot` (fn 0) calls TWO competing context subgraphs for 1 register (`x28`):
        // - Larger cold cluster (3 fns: 1 -> 2 -> 3, 0 PGO samples)
        // - Smaller hot cluster (2 fns: 4 -> 5, 250 PGO self samples)
        let make_passthrough = |id: u32, name: &str, callee: Option<u32>| -> SsaFn {
            let mut f = SsaFn::new(id, name.into());
            let b0 = f.new_block();
            let p = f.new_val(Ty::Ptr);
            let r = f.new_val(Ty::I64);
            f.params.push((AbiReg::Gpr(0), Ty::Ptr, p));
            f.blocks[b0.index()].insts.push(Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) });
            if let Some(c) = callee {
                f.blocks[b0.index()].insts.push(Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(c),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, p)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, r)],
                    lpad: None,
                    lpad_catch: false,
                })));
                let v2 = f.new_val(Ty::I64);
                let out = f.new_val(Ty::I64);
                f.blocks[b0.index()].insts.push(Inst::Load { dst: v2, ty: Ty::I64, ptr: p, off: 0 });
                f.blocks[b0.index()].insts.push(Inst::IntBin {
                    dst: out,
                    ty: Ty::I64,
                    op: IntBinOp::Add,
                    lhs: r,
                    rhs: v2,
                });
                f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);
            } else {
                f.blocks[b0.index()].insts.push(Inst::Load { dst: r, ty: Ty::I64, ptr: p, off: 0 });
                f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r)]);
            }
            f.verify().unwrap();
            f
        };

        let mut f0 = SsaFn::new(0, "_root".into());
        f0.is_exported = true;
        {
            let b0 = f0.new_block();
            let p_cold = f0.new_val(Ty::Ptr);
            let p_hot = f0.new_val(Ty::Ptr);
            let r1 = f0.new_val(Ty::I64);
            let r2 = f0.new_val(Ty::I64);
            let out = f0.new_val(Ty::I64);
            f0.params.push((AbiReg::Gpr(0), Ty::Ptr, p_cold));
            f0.params.push((AbiReg::Gpr(1), Ty::Ptr, p_hot));
            f0.blocks[b0.index()].insts.extend([
                Inst::Param { dst: p_cold, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: p_hot, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(1),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_cold)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(4),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_hot)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, r2)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::IntBin { dst: out, ty: Ty::I64, op: IntBinOp::Add, lhs: r1, rhs: r2 },
            ]);
            f0.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);
            f0.verify().unwrap();
        }
        let fns = vec![
            Some(f0),
            Some(make_passthrough(1, "_cold_a", Some(2))),
            Some(make_passthrough(2, "_cold_b", Some(3))),
            Some(make_passthrough(3, "_cold_c", None)),
            Some(make_passthrough(4, "_hot_tcx_a", Some(5))),
            Some(make_passthrough(5, "_hot_tcx_b", None)),
        ];

        // Without PGO, the larger 3-fn cluster (1,2,3) wins the single register `x28`.
        let no_pgo = analyze_context_pinning_with_slab_and_profile(
            None,
            &fns,
            &[0],
            &[],
            &[PinnedAbiReg::Arm64X28],
            None,
            None,
        );
        verify_context_pin_plan(&fns, &[0], &[], &no_pgo).expect("sound no-pgo plan");
        assert!(no_pgo.pinned_callee_slot(1).is_some(), "larger cold cluster wins without PGO");
        assert!(no_pgo.pinned_callee_slot(4).is_none());

        // With PGO (`_hot_tcx_a`/`_hot_tcx_b` have 250 self samples!), the hot cluster wins `x28`!
        let mut prof = ProfileData::new();
        prof.flags = crate::pgo_profile::FLAG_SAMPLE_BASED;
        let mut h4 = FuncProfile::new("_hot_tcx_a");
        h4.total_samples = 150;
        h4.entry_count = 160;
        prof.add_func(h4);
        let mut h5 = FuncProfile::new("_hot_tcx_b");
        h5.total_samples = 100;
        h5.entry_count = 100;
        prof.add_func(h5);
        prof.finalize();
        assert_eq!(prof.cold_threshold_samples, 0);
        assert!(prof.heat_score("_hot_tcx_a") > prof.heat_score("_cold_a"));

        let with_pgo = analyze_context_pinning_with_slab_and_profile(
            None,
            &fns,
            &[0],
            &[],
            &[PinnedAbiReg::Arm64X28],
            None,
            Some(&prof),
        );
        verify_context_pin_plan(&fns, &[0], &[], &with_pgo).expect("sound pgo plan");
        assert!(with_pgo.pinned_callee_slot(4).is_some(), "hot cluster must win x28 under PGO");
        assert!(with_pgo.pinned_callee_slot(5).is_some(), "hot leaf must win x28 under PGO");
        assert!(with_pgo.pinned_callee_slot(1).is_none(), "cold cluster must yield x28 to hot cluster");
    }

    #[test]
    fn wave136_pgo_switch_dag_freq_weights_hot_arm_over_cold_arms() {
        use crate::ir::{AbiReg, CallInfo, CallTarget, Inst, SsaFn, Terminator, Ty};
        use crate::pgo_profile::{CallEdgeProfile, FLAG_SAMPLE_BASED, FuncProfile, ProfileData};

        let fn_names: Vec<Box<str>> = vec!["_switch_fn".into(), "_hot_case_callee".into()];
        let mut f = SsaFn::new(0, fn_names[0].to_string());
        let b0 = f.new_block();
        let b_cold0 = f.new_block();
        let b_hot = f.new_block();
        let b_cold1 = f.new_block();
        let tag = f.new_val(Ty::I64);
        let c0 = f.new_val(Ty::I64);
        let c1 = f.new_val(Ty::I64);
        let rh = f.new_val(Ty::I64);
        f.blocks[b0.index()].insts.push(Inst::Param { dst: tag, ty: Ty::I64, reg: AbiReg::Gpr(0) });
        f.blocks[b0.index()].term = Terminator::Switch {
            ty: Ty::I64,
            val: tag,
            cases: vec![(0, b_cold0), (1, b_hot), (2, b_cold1)],
            default: b_cold0,
        };
        f.blocks[b_cold0.index()].insts.push(Inst::Const { dst: c0, ty: Ty::I64, val: 0 });
        f.blocks[b_cold0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c0)]);
        f.blocks[b_hot.index()].insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(1),
            args: Vec::new(),
            rets: vec![(AbiReg::Gpr(0), Ty::I64, rh)],
            lpad: None,
            lpad_catch: false,
        })));
        f.blocks[b_hot.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, rh)]);
        f.blocks[b_cold1.index()].insts.push(Inst::Const { dst: c1, ty: Ty::I64, val: 2 });
        f.blocks[b_cold1.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c1)]);
        f.verify().unwrap();

        let mut prof = ProfileData::new();
        prof.flags = FLAG_SAMPLE_BASED;
        let mut fp = FuncProfile::new("switch_fn");
        fp.total_samples = 200;
        fp.entry_count = 200;
        fp.call_edges.push(CallEdgeProfile {
            callsite_bb: u32::MAX,
            callee_hash: crate::pgo_profile::fn_name_hash("hot_case_callee"),
            callee_name: "hot_case_callee".into(),
            count: 180,
            is_indirect: false,
        });
        prof.add_func(fp);
        prof.finalize();

        let bpi = estimate_branch_probs_with_profile_and_names(&f, Some(&prof), &fn_names, &[]);
        assert!(
            bpi.block_freq(b_hot) > bpi.block_freq(b_cold0).saturating_mul(10),
            "PGO Switch arm with 180 samples must have >10x freq of unprofiled arms (hot={}, cold0={}, cold1={})",
            bpi.block_freq(b_hot),
            bpi.block_freq(b_cold0),
            bpi.block_freq(b_cold1)
        );
    }
}
