// Stage 1: code size (in 32-bit words) of every op.
kernel void cg_measure(
    device const Op*    ops        [[buffer(0)]],
    device const uint*  blob       [[buffer(1)]],
    device uint*        sizes      [[buffer(2)]],
    device atomic_uint* status     [[buffer(3)]],
    constant uint4&     dims       [[buffer(4)]],   // x = n_ops, y = flags (bit 0: strip, bit 1: far_calls), z = base_gid
    device const uint*  op_live    [[buffer(5)]],
    device const uint*  block_head [[buffer(6)]],
    uint tid [[thread_position_in_grid]]
) {
    uint gid = dims.z + tid;
    if (gid >= dims.x) return;
    if ((dims.y & 1u) != 0u && ((op_live[gid >> 5] >> (gid & 31u)) & 1u) == 0u) {
        sizes[gid] = 0u;
        return;
    }
    Op op = ops[gid];
    if ((dims.y & 2u) != 0u && (op.code == OP_CALL || op.code == OP_TAILCALL) && (op.flags & 7u) == 0u) {
        op.flags |= 1u;
    }
    bool can_next = gid + 1u < dims.x && ((block_head[(gid + 1u) >> 5] >> ((gid + 1u) & 31u)) & 1u) == 0u
        && ((dims.y & 1u) == 0u || ((op_live[(gid + 1u) >> 5] >> ((gid + 1u) & 31u)) & 1u) != 0u);
    uint w;
    if (op.code == OP_CONST) {
        w = op_words(blob, op);
        if (const_direct_reg(op) != 0u) {
            w -= 1u;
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
    } else if (op.code == OP_COPYN || op.code == OP_MEMCPY) {
        w = op_words(blob, op);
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
                w = stencil_words(blob, id);
                bool can_prev = gid > 0u && ((block_head[gid >> 5] >> (gid & 31u)) & 1u) == 0u
                    && ((dims.y & 1u) == 0u || ((op_live[(gid - 1u) >> 5] >> ((gid - 1u) & 31u)) & 1u) != 0u);
                uint mov_d = fill_d_mov(blob, op);
                bool skip_st = (mov_d != 0u && (uint(op.flags) & 0x1000u) != 0u)
                    || (can_next && can_skip_store(blob, op, ops[gid + 1u]));
                if (can_prev && can_forward(blob, ops[gid - 1u], op, id)) {
                    w -= 1u;
                }
                if (mov_d != 0u) {
                    w += 1u;
                }
                if (skip_st) {
                    w -= 1u;
                }
            }
        }
    }
    sizes[gid] = w;
}
