#include <metal_stdlib>
using namespace metal;

// Matches `concorde_codegen::ir::Op` (`#[repr(C)]`, 16 bytes).
struct IrOp {
    uchar  code;
    uchar  ty;
    ushort flags;
    uint   d;
    uint   a;
    uint   b;
};

// Matches `gpu_merge::GpuFnSpan` (`#[repr(C)]`, 48 bytes).
struct GpuFnSpan {
    uint cum_ops;
    uint src_op_lo;
    uint src_op_hi;
    uint dst_op_lo;
    uint cum_blks;
    uint src_blk_lo;
    uint src_blk_hi;
    uint dst_blk_lo;
    uint src_fid;
    uint dst_fid;
    uint _pad0;
    uint _pad1;
};

// Matches `gpu_merge::GpuBlockSpan` (`#[repr(C)]`, 16 bytes).
struct GpuBlockSpan {
    uint src_lo;
    uint src_hi;
    uint dst_lo;
    uint _pad;
};

// Matches `gpu_merge::GpuSpot` (`#[repr(C)]`, 16 bytes).
struct GpuSpot {
    uint off;
    uint len;
    uint to;
    uint _pad;
};

// Matches `gpu_merge::MergeParams` (`#[repr(C)]`, 80 bytes).
struct MergeParams {
    uint n_ops;
    uint n_blks;
    uint n_fns;
    uint fn_off;
    uint by_blk_off;
    uint by_blk_len;
    uint fmap_off;
    uint fmap_len;
    uint imp_off;
    uint imp_len;
    uint ro_off;
    uint ro_len;
    uint data_off;
    uint data_len;
    uint base_funcs;
    uint base_blocks;
    uint base_ro;
    uint base_data;
    uint ext_cap;
    uint _pad;
};

// Opcode numbers matching `concorde_codegen::opcodes` (verified by compile-time asserts in `gpu_merge.rs`).
constant uchar OP_GLOBALADDR = 6;
constant uchar OP_FUNCADDR   = 7;
constant uchar OP_BR         = 67;
constant uchar OP_JMPNZ      = 68;
constant uchar OP_JMPZ       = 69;
constant uchar OP_JMP_EQ     = 70;
constant uchar OP_JMP_SLE    = 75;
constant uchar OP_CALL       = 84;
constant uchar OP_CALLIND    = 85;
constant uchar OP_CALLEXT    = 86;
constant uchar OP_TAILCALL   = 112;
constant uint  LPAD_CATCH    = 0x80000000u;

// Maximum binary search iterations (covers up to 2^24 = 16,777,216 entries; strictly bounded for Rule 0).
constant uint MAX_BSEARCH = 24u;

static inline uint remap_block(
    uint b,
    GpuFnSpan f,
    device const GpuBlockSpan* by_blk,
    uint n_by_blk,
    uint base_blocks
) {
    if (b < base_blocks) {
        return b;
    }
    if (b >= f.src_blk_lo && b < f.src_blk_hi) {
        return f.dst_blk_lo + (b - f.src_blk_lo);
    }
    uint lo = 0u;
    uint hi = n_by_blk;
    for (uint iter = 0u; iter < MAX_BSEARCH && lo < hi; iter++) {
        uint mid = lo + ((hi - lo) >> 1);
        if (by_blk[mid].src_lo <= b) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    if (lo > 0u) {
        GpuBlockSpan bs = by_blk[lo - 1u];
        if (b < bs.src_hi) {
            return bs.dst_lo + (b - bs.src_lo);
        }
    }
    return 0xFFFFFFFFu;
}

static inline uint find_spot(
    device const GpuSpot* spots,
    uint count,
    uint base_len,
    uint o
) {
    if (o < base_len) {
        return o;
    }
    uint lo = 0u;
    uint hi = count;
    for (uint iter = 0u; iter < MAX_BSEARCH && lo < hi; iter++) {
        uint mid = lo + ((hi - lo) >> 1);
        if (spots[mid].off <= o) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    if (lo > 0u) {
        GpuSpot s = spots[lo - 1u];
        if (o < s.off + s.len) {
            return s.to + (o - s.off);
        }
    }
    return 0xFFFFFFFFu;
}

// Copies and rewrites one shard's lowered ops into `dst_ops`, recording `ext_calls` positions in `ext_buf`
// (`counters[0]`) and missing data-item counts in `counters[1]`.
kernel void lower_merge_ops(
    device const IrOp*         src_ops    [[buffer(0)]],
    device const GpuFnSpan*    all_fns    [[buffer(1)]],
    device const GpuBlockSpan* all_by_blk [[buffer(2)]],
    device const uint*         all_fmap   [[buffer(3)]],
    device const uint*         all_imap   [[buffer(4)]],
    device const GpuSpot*      all_spots  [[buffer(5)]],
    device IrOp*               dst_ops    [[buffer(6)]],
    device uint*               ext_buf    [[buffer(7)]],
    device atomic_uint*        counters   [[buffer(8)]],
    constant MergeParams&      p          [[buffer(9)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n_ops) {
        return;
    }
    uint lo = 0u;
    uint hi = p.n_fns;
    for (uint iter = 0u; iter < MAX_BSEARCH && lo < hi; iter++) {
        uint mid = lo + ((hi - lo) >> 1);
        if (all_fns[p.fn_off + mid].cum_ops <= gid) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    GpuFnSpan f = all_fns[p.fn_off + (lo - 1u)];
    uint k = gid - f.cum_ops;
    uint dst_idx = f.dst_op_lo + k;
    IrOp op = src_ops[f.src_op_lo + k];

    device const GpuBlockSpan* by_blk = all_by_blk + p.by_blk_off;

    // A call's landing pad (`block + 1`, with `LPAD_CATCH` in bit 31).
    if ((op.code == OP_CALL || op.code == OP_CALLIND || op.code == OP_CALLEXT)
        && ((op.b & ~LPAD_CATCH) != 0u)) {
        uint pad_blk = remap_block((op.b & ~LPAD_CATCH) - 1u, f, by_blk, p.by_blk_len, p.base_blocks);
        op.b = (pad_blk + 1u) | (op.b & LPAD_CATCH);
    }

    if (op.code == OP_CALL || op.code == OP_TAILCALL || op.code == OP_FUNCADDR) {
        if (op.a >= p.base_funcs) {
            uint idx = op.a - p.base_funcs;
            if (idx < p.fmap_len) {
                op.a = all_fmap[p.fmap_off + idx];
            }
        }
    } else if (op.code == OP_BR) {
        op.a = remap_block(op.a, f, by_blk, p.by_blk_len, p.base_blocks);
    } else if (op.code == OP_JMPNZ || op.code == OP_JMPZ) {
        op.b = remap_block(op.b, f, by_blk, p.by_blk_len, p.base_blocks);
    } else if (op.code >= OP_JMP_EQ && op.code <= OP_JMP_SLE) {
        op.d = remap_block(op.d, f, by_blk, p.by_blk_len, p.base_blocks);
    } else if (op.code == OP_GLOBALADDR) {
        if ((op.flags & 7u) == 2u) {
            if (op.a < p.imp_len) {
                op.a = all_imap[p.imp_off + op.a];
            }
            uint slot = atomic_fetch_add_explicit(&counters[0], 1u, memory_order_relaxed);
            if (slot < p.ext_cap) {
                ext_buf[slot] = dst_idx;
            }
        } else {
            uint mapped = ((op.flags & 1u) != 0u)
                ? find_spot(all_spots + p.ro_off, p.ro_len, p.base_ro, op.a)
                : find_spot(all_spots + p.data_off, p.data_len, p.base_data, op.a);
            op.a = mapped;
            if (mapped == 0xFFFFFFFFu) {
                atomic_fetch_add_explicit(&counters[1], 1u, memory_order_relaxed);
            }
        }
    } else if (op.code == OP_CALLEXT) {
        if (op.a < p.imp_len) {
            op.a = all_imap[p.imp_off + op.a];
        }
        uint slot = atomic_fetch_add_explicit(&counters[0], 1u, memory_order_relaxed);
        if (slot < p.ext_cap) {
            ext_buf[slot] = dst_idx;
        }
    }

    dst_ops[dst_idx] = op;
}

// Shifts and copies one shard's block start offsets into `dst_blks`.
kernel void lower_merge_blocks(
    device const uint*      src_blks [[buffer(0)]],
    device const GpuFnSpan* all_fns  [[buffer(1)]],
    device uint*            dst_blks [[buffer(2)]],
    constant MergeParams&   p        [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n_blks) {
        return;
    }
    uint lo = 0u;
    uint hi = p.n_fns;
    for (uint iter = 0u; iter < MAX_BSEARCH && lo < hi; iter++) {
        uint mid = lo + ((hi - lo) >> 1);
        if (all_fns[p.fn_off + mid].cum_blks <= gid) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    GpuFnSpan f = all_fns[p.fn_off + (lo - 1u)];
    uint j = gid - f.cum_blks;
    uint raw = src_blks[f.src_blk_lo + j];
    dst_blks[f.dst_blk_lo + j] =
        (raw < f.src_op_lo || raw > f.src_op_hi) ? 0xFFFFFFFFu : (raw - f.src_op_lo + f.dst_op_lo);
}

// Shifts and copies one shard's function start offsets into `dst_ffo`.
kernel void lower_merge_funcs(
    device const uint*      src_ffo [[buffer(0)]],
    device const GpuFnSpan* all_fns [[buffer(1)]],
    device uint*            dst_ffo [[buffer(2)]],
    constant MergeParams&   p       [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n_fns) {
        return;
    }
    GpuFnSpan f = all_fns[p.fn_off + gid];
    uint raw = src_ffo[f.src_fid];
    dst_ffo[f.dst_fid] = raw - f.src_op_lo + f.dst_op_lo;
}
