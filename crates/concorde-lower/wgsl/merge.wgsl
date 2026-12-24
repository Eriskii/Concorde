// WGSL port of concorde-lower/shaders/merge.metal. Constants (opcodes, LPAD_CATCH, MAX_BSEARCH) are prepended by
// `gpu_merge.rs` from the same Rust constants as the generated Metal shader.
//
// All storage buffers are flat u32 words and addressed through the binding-31 byte-offset table (`wgpu_off`):
// logical word k of binding N is at `(wgpu_off[N] >> 2) + k`.

@group(0) @binding(0) var<storage, read> b0: array<u32>;                 // ops: src_ops; blks: src_blks; funcs: src_ffo
@group(0) @binding(1) var<storage, read> b1: array<u32>;                 // all_fns (GpuFnSpan = 12 words)
@group(0) @binding(2) var<storage, read_write> b2: array<u32>;           // ops: all_by_blk; blks/funcs: dst
@group(0) @binding(3) var<storage, read> b3: array<u32>;                 // ops: all_fmap; blks/funcs: params
@group(0) @binding(4) var<storage, read> b4: array<u32>;                 // all_imap
@group(0) @binding(5) var<storage, read> b5: array<u32>;                 // all_spots (GpuSpot = 4 words)
@group(0) @binding(6) var<storage, read_write> b6: array<u32>;           // dst_ops (IrOp = 4 words)
@group(0) @binding(7) var<storage, read_write> b7: array<u32>;           // ext_buf
@group(0) @binding(8) var<storage, read_write> b8: array<atomic<u32>>;   // counters
@group(0) @binding(9) var<storage, read> b9: array<u32>;                 // MergeParams (20 words)
@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;

const FN_SPAN_WORDS: u32 = 12u;
const BLOCK_SPAN_WORDS: u32 = 4u;
const SPOT_WORDS: u32 = 4u;
const OP_WORDS: u32 = 4u;
const PARAM_WORDS: u32 = 20u;

fn fn_word(base_f: u32, fn_index: u32, field: u32) -> u32 {
    return b1[base_f + fn_index * FN_SPAN_WORDS + field];
}

fn remap_block(b: u32, fn_index: u32, base_f: u32, n_by_blk: u32, base_by: u32, base_blocks: u32) -> u32 {
    if (b < base_blocks) {
        return b;
    }
    let src_blk_lo = fn_word(base_f, fn_index, 5u);
    let src_blk_hi = fn_word(base_f, fn_index, 6u);
    if (b >= src_blk_lo && b < src_blk_hi) {
        return fn_word(base_f, fn_index, 7u) + (b - src_blk_lo);
    }
    var lo = 0u;
    var hi = n_by_blk;
    for (var iter = 0u; iter < MAX_BSEARCH && lo < hi; iter = iter + 1u) {
        let mid = lo + ((hi - lo) >> 1u);
        if (b2[base_by + mid * BLOCK_SPAN_WORDS] <= b) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    if (lo > 0u) {
        let si = base_by + (lo - 1u) * BLOCK_SPAN_WORDS;
        let src_lo = b2[si];
        let src_hi = b2[si + 1u];
        let dst_lo = b2[si + 2u];
        if (b < src_hi) {
            return dst_lo + (b - src_lo);
        }
    }
    return 0xFFFFFFFFu;
}

fn find_spot(spots_base: u32, count: u32, base_len: u32, o: u32) -> u32 {
    if (o < base_len) {
        return o;
    }
    var lo = 0u;
    var hi = count;
    for (var iter = 0u; iter < MAX_BSEARCH && lo < hi; iter = iter + 1u) {
        let mid = lo + ((hi - lo) >> 1u);
        if (b5[spots_base + mid * SPOT_WORDS] <= o) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    if (lo > 0u) {
        let si = spots_base + (lo - 1u) * SPOT_WORDS;
        let off = b5[si];
        let len = b5[si + 1u];
        let to = b5[si + 2u];
        if (o < off + len) {
            return to + (o - off);
        }
    }
    return 0xFFFFFFFFu;
}

@compute @workgroup_size(256)
fn lower_merge_ops(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pb = wgpu_off[9] >> 2u;
    let n_ops = b9[pb];
    if (gid.x >= n_ops) {
        return;
    }
    let n_fns = b9[pb + 2u];
    let fn_off = b9[pb + 3u];
    let by_blk_off = b9[pb + 4u];
    let by_blk_len = b9[pb + 5u];
    let fmap_off = b9[pb + 6u];
    let fmap_len = b9[pb + 7u];
    let imp_off = b9[pb + 8u];
    let imp_len = b9[pb + 9u];
    let ro_off = b9[pb + 10u];
    let ro_len = b9[pb + 11u];
    let data_off = b9[pb + 12u];
    let data_len = b9[pb + 13u];
    let base_funcs = b9[pb + 14u];
    let base_blocks = b9[pb + 15u];
    let base_ro = b9[pb + 16u];
    let base_data = b9[pb + 17u];
    let ext_cap = b9[pb + 18u];

    let base_f = wgpu_off[1] >> 2u;
    var lo = 0u;
    var hi = n_fns;
    for (var iter = 0u; iter < MAX_BSEARCH && lo < hi; iter = iter + 1u) {
        let mid = lo + ((hi - lo) >> 1u);
        if (b1[base_f + (fn_off + mid) * FN_SPAN_WORDS] <= gid.x) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    let fi = fn_off + (lo - 1u);
    let cum_ops = fn_word(base_f, fi, 0u);
    let src_op_lo = fn_word(base_f, fi, 1u);
    let dst_op_lo = fn_word(base_f, fi, 3u);
    let k = gid.x - cum_ops;
    let dst_idx = dst_op_lo + k;
    let src_idx = src_op_lo + k;

    let base0 = wgpu_off[0] >> 2u;
    let oi = base0 + src_idx * OP_WORDS;
    let w0 = b0[oi];
    var op_d = b0[oi + 1u];
    var op_a = b0[oi + 2u];
    var op_b = b0[oi + 3u];
    let code = w0 & 0xFFu;
    let flags = (w0 >> 16u) & 0xFFFFu;

    let base_by = (wgpu_off[2] >> 2u) + by_blk_off * BLOCK_SPAN_WORDS;
    let base_fmap = (wgpu_off[3] >> 2u) + fmap_off;
    let base_imap = (wgpu_off[4] >> 2u) + imp_off;
    let base5 = wgpu_off[5] >> 2u;
    let base_ro_spots = base5 + ro_off * SPOT_WORDS;
    let base_data_spots = base5 + data_off * SPOT_WORDS;
    let base_counters = wgpu_off[8] >> 2u;
    let base_ext = wgpu_off[7] >> 2u;

    // A call's landing pad (`block + 1`, with `LPAD_CATCH` in bit 31).
    if ((code == OP_CALL || code == OP_CALLIND || code == OP_CALLEXT) && ((op_b & ~LPAD_CATCH) != 0u)) {
        let pad_blk = remap_block((op_b & ~LPAD_CATCH) - 1u, fi, base_f, by_blk_len, base_by, base_blocks);
        op_b = (pad_blk + 1u) | (op_b & LPAD_CATCH);
    }

    if (code == OP_CALL || code == OP_TAILCALL || code == OP_FUNCADDR) {
        if (op_a >= base_funcs) {
            let idx = op_a - base_funcs;
            if (idx < fmap_len) {
                op_a = b3[base_fmap + idx];
            }
        }
    } else if (code == OP_BR) {
        op_a = remap_block(op_a, fi, base_f, by_blk_len, base_by, base_blocks);
    } else if (code == OP_JMPNZ || code == OP_JMPZ) {
        op_b = remap_block(op_b, fi, base_f, by_blk_len, base_by, base_blocks);
    } else if (code >= OP_JMP_EQ && code <= OP_JMP_SLE) {
        op_d = remap_block(op_d, fi, base_f, by_blk_len, base_by, base_blocks);
    } else if (code == OP_GLOBALADDR) {
        if ((flags & 7u) == 2u) {
            if (op_a < imp_len) {
                op_a = b4[base_imap + op_a];
            }
            let slot = atomicAdd(&b8[base_counters], 1u);
            if (slot < ext_cap) {
                b7[base_ext + slot] = dst_idx;
            }
        } else {
            var mapped = 0u;
            if ((flags & 1u) != 0u) {
                mapped = find_spot(base_ro_spots, ro_len, base_ro, op_a);
            } else {
                mapped = find_spot(base_data_spots, data_len, base_data, op_a);
            }
            op_a = mapped;
            if (mapped == 0xFFFFFFFFu) {
                let miss = atomicAdd(&b8[base_counters + 1u], 1u);
            }
        }
    } else if (code == OP_CALLEXT) {
        if (op_a < imp_len) {
            op_a = b4[base_imap + op_a];
        }
        let slot = atomicAdd(&b8[base_counters], 1u);
        if (slot < ext_cap) {
            b7[base_ext + slot] = dst_idx;
        }
    }

    let base6 = wgpu_off[6] >> 2u;
    let di = base6 + dst_idx * OP_WORDS;
    b6[di] = w0;
    b6[di + 1u] = op_d;
    b6[di + 2u] = op_a;
    b6[di + 3u] = op_b;
}

@compute @workgroup_size(256)
fn lower_merge_blocks(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pb = wgpu_off[3] >> 2u;
    let n_blks = b3[pb + 1u];
    if (gid.x >= n_blks) {
        return;
    }
    let n_fns = b3[pb + 2u];
    let fn_off = b3[pb + 3u];
    let base_f = wgpu_off[1] >> 2u;
    var lo = 0u;
    var hi = n_fns;
    for (var iter = 0u; iter < MAX_BSEARCH && lo < hi; iter = iter + 1u) {
        let mid = lo + ((hi - lo) >> 1u);
        if (b1[base_f + (fn_off + mid) * FN_SPAN_WORDS + 4u] <= gid.x) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    let fi = fn_off + (lo - 1u);
    let cum_blks = fn_word(base_f, fi, 4u);
    let j = gid.x - cum_blks;
    let src_blk_lo = fn_word(base_f, fi, 5u);
    let dst_blk_lo = fn_word(base_f, fi, 7u);
    let src_op_lo = fn_word(base_f, fi, 1u);
    let src_op_hi = fn_word(base_f, fi, 2u);
    let dst_op_lo = fn_word(base_f, fi, 3u);
    let raw = b0[(wgpu_off[0] >> 2u) + src_blk_lo + j];
    var outv = 0xFFFFFFFFu;
    if (raw >= src_op_lo && raw <= src_op_hi) {
        outv = raw - src_op_lo + dst_op_lo;
    }
    b2[(wgpu_off[2] >> 2u) + dst_blk_lo + j] = outv;
}

@compute @workgroup_size(256)
fn lower_merge_funcs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pb = wgpu_off[3] >> 2u;
    let n_fns = b3[pb + 2u];
    if (gid.x >= n_fns) {
        return;
    }
    let fn_off = b3[pb + 3u];
    let base_f = wgpu_off[1] >> 2u;
    let fi = fn_off + gid.x;
    let src_fid = fn_word(base_f, fi, 8u);
    let dst_fid = fn_word(base_f, fi, 9u);
    let src_op_lo = fn_word(base_f, fi, 1u);
    let dst_op_lo = fn_word(base_f, fi, 3u);
    let raw = b0[(wgpu_off[0] >> 2u) + src_fid];
    b2[(wgpu_off[2] >> 2u) + dst_fid] = raw - src_op_lo + dst_op_lo;
}
