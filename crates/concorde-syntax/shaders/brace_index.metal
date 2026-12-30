// Parallel stably-sorted (file_id, brace_depth) radix-sort O(1) brace-jump table (`W136-09`).
//
// Pipeline (zero CPU readbacks inside one CommandBatch):
//   1. `brace_mark_and_init`: emit delimiter flags (0/1) & depth deltas (+1/-1/0), init jump/file_err = NONE.
//   2. `concorde_gpu::scan::encode_scan_u32`: exclusive prefix sum of deltas -> global depth `dep[0..=n]`.
//   3. `concorde_gpu::compact::encode_select_indices`: compact delimiter token indices -> `delim_pos[0..m]`.
//   4. `brace_plan_indirect`: write indirect threadgroup count `[(m + 255) / 256, 1, 1]`.
//   5. `brace_build_keys_{u32,u64}`: compute per-file `(file_id << depth_bits) | (pair_depth + depth_bias)`.
//   6. `concorde_gpu::radix::encode_radix_sort_{u32,u64}`: stable LSD radix sort of `(key, tok)` pairs.
//   7. `brace_pair_{u32,u64}`: O(1) adjacent pair matching + per-file mismatch/unbalanced error reporting.

struct BraceParams {
    uint n;
    uint n_files;
    uint depth_bits;
    uint depth_bias;
    uint braces_only;
};

inline bool bi_is_open(uint k, uint braces_only) {
    return braces_only != 0u
        ? (k == TK_OPEN_BRACE)
        : (k == TK_OPEN_PAREN || k == TK_OPEN_BRACKET || k == TK_OPEN_BRACE);
}

inline bool bi_is_close(uint k, uint braces_only) {
    return braces_only != 0u
        ? (k == TK_CLOSE_BRACE)
        : (k == TK_CLOSE_PAREN || k == TK_CLOSE_BRACKET || k == TK_CLOSE_BRACE);
}

inline uint bi_file_of(device const uint* file_tok, uint n_files, uint tok) {
    uint a = 0u, b = n_files;
    while (b - a > 1u) {
        uint mid = (a + b) >> 1;
        if (file_tok[mid] <= tok) a = mid; else b = mid;
    }
    return a;
}

kernel void brace_mark_and_init(
    device const uchar*  kind     [[buffer(0)]],
    device uint*         flags    [[buffer(1)]],
    device uint*         delta    [[buffer(2)]],
    device uint*         jump     [[buffer(3)]],
    device uint*         file_err [[buffer(4)]],
    constant BraceParams& P       [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < P.n) {
        uint k = kind[i];
        bool op = bi_is_open(k, P.braces_only);
        bool cl = bi_is_close(k, P.braces_only);
        flags[i] = (op || cl) ? 1u : 0u;
        delta[i] = op ? 1u : (cl ? 0xFFFFFFFFu : 0u);
        jump[i] = NONE;
    } else if (i == P.n) {
        delta[P.n] = 0u;
    }
    if (i < P.n_files) {
        file_err[i] = NONE;
    }
}

kernel void brace_plan_indirect(
    device const uint* n_delims [[buffer(0)]],
    device uint*       indirect [[buffer(1)]],
    uint i [[thread_position_in_grid]]
) {
    if (i != 0u) return;
    uint m = n_delims[0];
    indirect[0] = (m + 255u) >> 8;
    indirect[1] = 1u;
    indirect[2] = 1u;
}

kernel void brace_build_keys_u32(
    device const uchar*  kind      [[buffer(0)]],
    device const uint*   dep       [[buffer(1)]],
    device const uint*   file_tok  [[buffer(2)]],
    device const uint*   delim_pos [[buffer(3)]],
    device const uint*   n_delims  [[buffer(4)]],
    device uint*         keys      [[buffer(5)]],
    constant BraceParams& P        [[buffer(6)]],
    uint d [[thread_position_in_grid]]
) {
    if (d >= n_delims[0]) return;
    uint tok = delim_pos[d];
    uint f = bi_file_of(file_tok, P.n_files, tok);
    uint rel_dep = dep[tok] - dep[file_tok[f]];
    uint k = kind[tok];
    uint pair_dep = bi_is_open(k, P.braces_only) ? rel_dep : (rel_dep - 1u);
    uint biased = pair_dep + P.depth_bias;
    keys[d] = (f << P.depth_bits) | biased;
}

kernel void brace_build_keys_u64(
    device const uchar*  kind      [[buffer(0)]],
    device const uint*   dep       [[buffer(1)]],
    device const uint*   file_tok  [[buffer(2)]],
    device const uint*   delim_pos [[buffer(3)]],
    device const uint*   n_delims  [[buffer(4)]],
    device ulong*        keys      [[buffer(5)]],
    constant BraceParams& P        [[buffer(6)]],
    uint d [[thread_position_in_grid]]
) {
    if (d >= n_delims[0]) return;
    uint tok = delim_pos[d];
    uint f = bi_file_of(file_tok, P.n_files, tok);
    uint rel_dep = dep[tok] - dep[file_tok[f]];
    uint k = kind[tok];
    uint pair_dep = bi_is_open(k, P.braces_only) ? rel_dep : (rel_dep - 1u);
    uint biased = pair_dep + P.depth_bias;
    keys[d] = (ulong(f) << P.depth_bits) | ulong(biased);
}

kernel void brace_pair_u32(
    device const uchar*  kind      [[buffer(0)]],
    device const uint*   keys      [[buffer(1)]],
    device const uint*   delim_pos [[buffer(2)]],
    device const uint*   n_delims  [[buffer(3)]],
    device uint*         jump      [[buffer(4)]],
    device atomic_uint*  file_err  [[buffer(5)]],
    constant BraceParams& P        [[buffer(6)]],
    uint s [[thread_position_in_grid]]
) {
    uint m = n_delims[0];
    if (s >= m) return;
    uint tok = delim_pos[s];
    uint k = kind[tok];
    uint my_key = keys[s];
    uint f = my_key >> P.depth_bits;
    if (bi_is_open(k, P.braces_only)) {
        if (s + 1u < m && keys[s + 1u] == my_key) {
            uint partner = delim_pos[s + 1u];
            jump[tok] = partner;
            jump[partner] = tok;
            if (uint(kind[partner]) != k + 1u) {
                atomic_fetch_min_explicit(&file_err[f], tok, memory_order_relaxed);
            }
        } else {
            atomic_fetch_min_explicit(&file_err[f], tok, memory_order_relaxed);
        }
    } else if (s == 0u || keys[s - 1u] != my_key) {
        atomic_fetch_min_explicit(&file_err[f], tok, memory_order_relaxed);
    }
}

kernel void brace_pair_u64(
    device const uchar*  kind      [[buffer(0)]],
    device const ulong*  keys      [[buffer(1)]],
    device const uint*   delim_pos [[buffer(2)]],
    device const uint*   n_delims  [[buffer(3)]],
    device uint*         jump      [[buffer(4)]],
    device atomic_uint*  file_err  [[buffer(5)]],
    constant BraceParams& P        [[buffer(6)]],
    uint s [[thread_position_in_grid]]
) {
    uint m = n_delims[0];
    if (s >= m) return;
    uint tok = delim_pos[s];
    uint k = kind[tok];
    ulong my_key = keys[s];
    uint f = uint(my_key >> P.depth_bits);
    if (bi_is_open(k, P.braces_only)) {
        if (s + 1u < m && keys[s + 1u] == my_key) {
            uint partner = delim_pos[s + 1u];
            jump[tok] = partner;
            jump[partner] = tok;
            if (uint(kind[partner]) != k + 1u) {
                atomic_fetch_min_explicit(&file_err[f], tok, memory_order_relaxed);
            }
        } else {
            atomic_fetch_min_explicit(&file_err[f], tok, memory_order_relaxed);
        }
    } else if (s == 0u || keys[s - 1u] != my_key) {
        atomic_fetch_min_explicit(&file_err[f], tok, memory_order_relaxed);
    }
}
