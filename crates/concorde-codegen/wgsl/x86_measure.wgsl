// WGSL port of x86_measure (pass 1: exact byte length per op).

fn x86_src_value(src: u32, op: X86Op, counts: vec4<u32>, st: ptr<function, EmitState>) -> U64 {
    // Never called in measurement (do_patch is always false).
    return U64(0u, 0u);
}

@compute @workgroup_size(256)
fn x86_measure(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let n_ops = counts_at(0u);
    let strip_flag = counts_at(3u);
    let gid = base_gid_val() + gid3.x;
    if (gid >= n_ops) { return; }
    if ((strip_flag & 1u) != 0u && ((live_word(gid >> 5u) >> (gid & 31u)) & 1u) == 0u) {
        sizes_set(gid, 0u);
        return;
    }
    let op = load_x86_op(gid);
    let id = x86_stencil_id(op);
    if (id == X86_NO_STENCIL) {
        sizes_set(gid, 0u);
        return;
    }
    let counts4 = vec4<u32>(counts_at(0u), counts_at(1u), counts_at(2u), counts_at(3u));
    var st = EmitState(0u, 0u, false, false, false);
    if (x86_try_direct(op, false, U64(0u, 0u), counts4, &st)) {
        sizes_set(gid, st.n);
        return;
    }
    var len = meta_at(2u * id + 1u) & 0xFFu;
    let ra = x86_cache_reg(x86_unpack_ca(op.flags));
    if (ra != 0xFFu) {
        let sw = x86_ca_slot_width(op);
        if (sw.y != 0u) { len = len + x86_st_rsp_len(ra, sw.y); }
    }
    let rb = x86_cache_reg(x86_unpack_cb(op.flags));
    if (rb != 0xFFu) {
        let sw = x86_cb_slot_width(op);
        if (sw.y != 0u) { len = len + x86_st_rsp_len(rb, sw.y); }
    }
    let rd = x86_cache_reg(x86_unpack_fd(op.flags));
    if (rd != 0xFFu) {
        if (op.code == OP_STORE_IDX) {
            len = len + x86_st_rsp_len(rd, 8u);
        } else {
            let fw = x86_fd_src_width(op);
            if (fw.x != 0xFFu) { len = len + x86_mov_from_reg_len(rd, fw.x, fw.y); }
        }
    }
    sizes_set(gid, len);
}
