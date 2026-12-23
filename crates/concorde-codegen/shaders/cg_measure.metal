// Stage 1: code size (in 32-bit words) of every op.
kernel void cg_measure(
    device const Op*    ops         [[buffer(0)]],
    device const uint*  blob        [[buffer(1)]],
    device uint*        sizes       [[buffer(2)]],
    device atomic_uint* status      [[buffer(3)]],
    constant uint4&     dims        [[buffer(4)]],   // x = n_ops, y = flags (bit 0: strip, bit 1: all_far, bit 2: sel_far), z = base_gid, w = n_blocks
    device const uint*  op_live     [[buffer(5)]],
    device const uint*  block_head  [[buffer(6)]],
    device const uint*  block_first [[buffer(7)]],
    device const uint*  far_bits    [[buffer(8)]],
    uint tid [[thread_position_in_grid]]
) {
    uint gid = dims.z + tid;
    if (gid >= dims.x) return;
    if ((dims.y & 1u) != 0u && ((op_live[gid >> 5] >> (gid & 31u)) & 1u) == 0u) {
        sizes[gid] = 0u;
        return;
    }
    Op op = ops[gid];
    bool strip = (dims.y & 1u) != 0u;
    bool next_live = gid + 1u < dims.x
        && (!strip || ((op_live[(gid + 1u) >> 5] >> ((gid + 1u) & 31u)) & 1u) != 0u);
    if (is_fallthrough_br(ops, op, gid, dims.x, block_first, dims.w, op_live, strip)) {
        sizes[gid] = 0u;
        return;
    }
    op = with_short_branch(op, gid, dims.x, block_first, dims.w);
    bool is_far = ((dims.y & 2u) != 0u)
        || (((dims.y & 4u) != 0u) && (((far_bits[gid >> 5] >> (gid & 31u)) & 1u) != 0u));
    if (is_far) {
        uint sub = uint(op.flags) & 7u;
        if (op.code == OP_CALL && sub == 0u) {
            op.flags |= 1u;
        } else if (op.code == OP_TAILCALL && op.ty == 3u) {
            if (sub == 0u || sub == 2u) op.flags |= 1u;
            else if (sub >= 4u) op.ty = 7u;
        }
    }
    bool can_next = next_live && ((block_head[(gid + 1u) >> 5] >> ((gid + 1u) & 31u)) & 1u) == 0u;
    uint w;
    if (op.code == OP_RAW_A64) {
        w = op.b;
    } else if (op.code == OP_CONST) {
        if (const_zero_store(op)) {
            w = 1u;
        } else {
            w = op_words(blob, op);
            if (const_direct_reg(op) != 0u) {
                if ((uint(op.flags) & 0x1000u) != 0u) {
                    w -= 1u;
                }
            } else {
                uint mov_d = fill_d_mov(blob, op);
                bool skip_st = (mov_d != 0u && (uint(op.flags) & 0x1000u) != 0u)
                    || (can_next && can_skip_store(blob, op, ops[gid + 1u]));
                if (mov_d != 0u) {
                    w += 1u;
                }
                if (skip_st) {
                    w -= 1u;
                }
            }
        }
    } else if (op.code == OP_COPYN || op.code == OP_MEMCPY) {
        w = op_words(blob, op);
        if (op.code == OP_MEMCPY) {
            bool can_prev = gid > 0u && ((block_head[gid >> 5] >> (gid & 31u)) & 1u) == 0u
                && (!strip || ((op_live[(gid - 1u) >> 5] >> ((gid - 1u) & 31u)) & 1u) != 0u);
            uint mc_mask = can_prev ? can_forward_memcpy_mask(op_prod_kind(blob, ops[gid - 1u]), ops[gid - 1u], op) : 0u;
            if (mc_mask == 1u || mc_mask == 2u) {
                w -= 1u;
            }
        }
    } else {
        uint id = stencil_id(blob, op);
        if (id == NO_STENCIL) {
            atomic_fetch_max_explicit(&status[0], gid + 1u, memory_order_relaxed);
            w = 0u;
        } else {
            uint drw = direct_reg_words(op, id);
            if (drw != NO_DIRECT) {
                w = drw;
            } else {
                uint nw = stencil_words(blob, id);
                uint info1 = blob[blob[3] + 2u * id + 1u];
                bool can_prev = gid > 0u && ((block_head[gid >> 5] >> (gid & 31u)) & 1u) == 0u
                    && (!strip || ((op_live[(gid - 1u) >> 5] >> ((gid - 1u) & 31u)) & 1u) != 0u);
                uint prev_prod = can_prev ? op_prod_kind(blob, ops[gid - 1u]) : 0u;
                bool is_mem_x9 = op.code == OP_LOAD || op.code == OP_LOAD_IDX || op.code == OP_STORE || op.code == OP_STORE_IDX;
                uint x9_reg = skip_x9_base_reg(op);
                uint skip_w0, skip_w1, skip_w2;
                if (is_mem_x9) {
                    bool fwd_x9_d = (x9_reg == 0u) && (prev_prod != 0u) && can_fwd_x9_direct(op)
                        && can_forward_x9_p(prev_prod, info1, ops[gid - 1u], op);
                    skip_w0 = (x9_reg != 0u || fwd_x9_d) ? 1u : 0u;
                    skip_w1 = (store_val_cache_reg(op) != 0u || load_idx_cache_reg(op) != 0u
                        || (x9_reg != 0u && prev_prod != 0u && can_forward_store_val_p(prev_prod, ops[gid - 1u], op))) ? 1u : 0u;
                    skip_w2 = (store_idx_cache_reg(op) != 0u) ? 1u : 0u;
                } else {
                    uint ra_p = patch_ra_reg(op, info1);
                    uint rb_p = patch_rb_reg(op, info1);
                    bool fwd_w3 = (ra_p == 0u) && can_prev && can_forward_ovf_w3(ops[gid - 1u], op);
                    skip_w0 = ((ra_p != 0u) || fwd_w3 || (prev_prod != 0u && can_forward_p(prev_prod, info1, ops[gid - 1u], op))) ? 1u : 0u;
                    skip_w1 = (rb_p != 0u) ? 1u : 0u;
                    skip_w2 = 0u;
                }
                uint n_skip = skip_w0 + skip_w1 + skip_w2;
                uint mov_d = fill_d_mov(blob, op);
                uint skip_st = ((mov_d != 0u && (uint(op.flags) & 0x1000u) != 0u)
                    || (can_next && can_skip_store(blob, op, ops[gid + 1u]))) ? 1u : 0u;
                uint body_len = nw - skip_st - n_skip;
                bool patch_rd = (mov_d != 0u) && (((info1 >> 29u) & 1u) != 0u)
                    && ((skip_st != 0u) ? (body_len >= 1u) : (body_len >= 2u));
                w = body_len + ((mov_d != 0u && !patch_rd) ? 1u : 0u);
            }
        }
    }
    sizes[gid] = w;
}
