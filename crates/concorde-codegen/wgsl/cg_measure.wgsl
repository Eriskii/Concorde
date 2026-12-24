// WGSL port of shaders/cg_measure.metal (Stage 1: code size in 32-bit words of every op).

@group(0) @binding(0) var<storage, read> ops: array<u32>;
@group(0) @binding(1) var<storage, read> blob: array<u32>;
@group(0) @binding(2) var<storage, read_write> sizes: array<u32>;
@group(0) @binding(3) var<storage, read_write> status: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read> dims_buf: array<u32>;
@group(0) @binding(5) var<storage, read> op_live: array<u32>;
@group(0) @binding(6) var<storage, read> block_head: array<u32>;
@group(0) @binding(7) var<storage, read> block_first: array<u32>;
@group(0) @binding(8) var<storage, read> far_bits: array<u32>;
@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;

fn ops_word(idx: u32) -> u32 { return ops[(wgpu_off[0] >> 2u) + idx]; }
fn blob_at(idx: u32) -> u32 { return blob[(wgpu_off[1] >> 2u) + idx]; }
fn sizes_set(idx: u32, v: u32) { sizes[(wgpu_off[2] >> 2u) + idx] = v; }
fn status_max(idx: u32, v: u32) {
    atomicMax(&status[(wgpu_off[3] >> 2u) + idx], v);
}
fn dims_at(i: u32) -> u32 { return dims_buf[(wgpu_off[4] >> 2u) + i]; }
fn live_word(i: u32) -> u32 { return op_live[(wgpu_off[5] >> 2u) + i]; }
fn block_head_word(i: u32) -> u32 { return block_head[(wgpu_off[6] >> 2u) + i]; }
fn block_first_at(idx: u32) -> u32 { return block_first[(wgpu_off[7] >> 2u) + idx]; }
fn far_bits_word(i: u32) -> u32 { return far_bits[(wgpu_off[8] >> 2u) + i]; }

@compute @workgroup_size(256)
fn cg_measure(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let n_ops = dims_at(0u);
    let flags = dims_at(1u);
    let gid = dims_at(2u) + gid3.x;
    let n_blocks = dims_at(3u);
    if (gid >= n_ops) { return; }
    let strip = (flags & 1u) != 0u;
    if (strip && ((live_word(gid >> 5u) >> (gid & 31u)) & 1u) == 0u) {
        sizes_set(gid, 0u);
        return;
    }
    var op = load_op(gid);
    if (is_fallthrough_br(op, gid, n_ops, n_blocks, strip)) {
        sizes_set(gid, 0u);
        return;
    }
    op = with_short_branch(op, gid, n_ops, n_blocks);
    var is_far = (flags & 2u) != 0u;
    if (!is_far && (flags & 4u) != 0u) {
        is_far = ((far_bits_word(gid >> 5u) >> (gid & 31u)) & 1u) != 0u;
    }
    if (is_far) {
        let sub = op.flags & 7u;
        if (op.code == OP_CALL && sub == 0u) {
            op.flags = op.flags | 1u;
        } else if (op.code == OP_TAILCALL && op.ty == 3u) {
            if (sub == 0u || sub == 2u) { op.flags = op.flags | 1u; }
            else if (sub >= 4u) { op.ty = 7u; }
        }
    }
    var next_live = false;
    if (gid + 1u < n_ops) {
        if (strip) {
            next_live = ((live_word((gid + 1u) >> 5u) >> ((gid + 1u) & 31u)) & 1u) != 0u;
        } else {
            next_live = true;
        }
    }
    var can_next = false;
    if (next_live) {
        can_next = ((block_head_word((gid + 1u) >> 5u) >> ((gid + 1u) & 31u)) & 1u) == 0u;
    }
    var w = 0u;
    if (op.code == OP_RAW_A64) {
        w = op.b;
    } else if (op.code == OP_CONST) {
        if (const_zero_store(op)) {
            w = 1u;
        } else {
            w = op_words(op);
            if (const_direct_reg(op) != 0u) {
                if ((op.flags & 0x1000u) != 0u) {
                    w = w - 1u;
                }
            } else {
                let mov_d = fill_d_mov(op);
                var skip_st = mov_d != 0u && (op.flags & 0x1000u) != 0u;
                if (!skip_st && can_next) {
                    skip_st = can_skip_store(op, load_op(gid + 1u));
                }
                if (mov_d != 0u) { w = w + 1u; }
                if (skip_st) { w = w - 1u; }
            }
        }
    } else if (op.code == OP_COPYN || op.code == OP_MEMCPY) {
        w = op_words(op);
        if (op.code == OP_MEMCPY) {
            var can_prev = false;
            if (gid > 0u) {
                can_prev = ((block_head_word(gid >> 5u) >> (gid & 31u)) & 1u) == 0u;
                if (can_prev && strip) {
                    can_prev = ((live_word((gid - 1u) >> 5u) >> ((gid - 1u) & 31u)) & 1u) != 0u;
                }
            }
            var mc_mask = 0u;
            if (can_prev) {
                let prev = load_op(gid - 1u);
                mc_mask = can_forward_memcpy_mask(op_prod_kind(prev), prev, op);
            }
            if (mc_mask == 1u || mc_mask == 2u) {
                w = w - 1u;
            }
        }
    } else {
        let id = stencil_id(op);
        if (id == NO_STENCIL) {
            status_max(0u, gid + 1u);
            w = 0u;
        } else {
            let drw = direct_reg_words(op, id);
            if (drw != NO_DIRECT) {
                w = drw;
            } else {
                let nw = stencil_words(id);
                let info1 = blob_at(blob_at(3u) + 2u * id + 1u);
                var can_prev = false;
                if (gid > 0u) {
                    can_prev = ((block_head_word(gid >> 5u) >> (gid & 31u)) & 1u) == 0u;
                    if (can_prev && strip) {
                        can_prev = ((live_word((gid - 1u) >> 5u) >> ((gid - 1u) & 31u)) & 1u) != 0u;
                    }
                }
                var prev_op = Op(0u, 0u, 0u, 0u, 0u, 0u);
                var prev_prod = 0u;
                if (can_prev) {
                    prev_op = load_op(gid - 1u);
                    prev_prod = op_prod_kind(prev_op);
                }
                let is_mem_x9 = op.code == OP_LOAD || op.code == OP_LOAD_IDX
                    || op.code == OP_STORE || op.code == OP_STORE_IDX;
                let x9_reg = skip_x9_base_reg(op);
                var skip_w0 = 0u;
                var skip_w1 = 0u;
                var skip_w2 = 0u;
                if (is_mem_x9) {
                    let fwd_x9_d = x9_reg == 0u && prev_prod != 0u && can_fwd_x9_direct(op)
                        && can_forward_x9_p(prev_prod, info1, prev_op, op);
                    skip_w0 = select(0u, 1u, x9_reg != 0u || fwd_x9_d);
                    skip_w1 = select(0u, 1u,
                        store_val_cache_reg(op) != 0u || load_idx_cache_reg(op) != 0u
                        || (x9_reg != 0u && prev_prod != 0u
                            && can_forward_store_val_p(prev_prod, prev_op, op)));
                    skip_w2 = select(0u, 1u, store_idx_cache_reg(op) != 0u);
                } else {
                    let ra_p = patch_ra_reg(op, info1);
                    let rb_p = patch_rb_reg(op, info1);
                    let fwd_w3 = ra_p == 0u && can_prev && can_forward_ovf_w3(prev_op, op);
                    skip_w0 = select(0u, 1u,
                        ra_p != 0u || fwd_w3
                        || (prev_prod != 0u && can_forward_p(prev_prod, info1, prev_op, op)));
                    skip_w1 = select(0u, 1u, rb_p != 0u);
                    skip_w2 = 0u;
                }
                let n_skip = skip_w0 + skip_w1 + skip_w2;
                let mov_d = fill_d_mov(op);
                var skip_st = mov_d != 0u && (op.flags & 0x1000u) != 0u;
                if (!skip_st && can_next) {
                    skip_st = can_skip_store(op, load_op(gid + 1u));
                }
                let body_len = nw - select(0u, 1u, skip_st) - n_skip;
                let patch_rd = mov_d != 0u && ((info1 >> 29u) & 1u) != 0u
                    && select(body_len >= 2u, body_len >= 1u, skip_st);
                w = body_len + select(0u, 1u, mov_d != 0u && !patch_rd);
            }
        }
    }
    sizes_set(gid, w);
}
