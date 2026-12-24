// WGSL port of x86_emit (pass 2: emit exact x86_64 bytes and patch all holes).

fn x86_first_vm(id: u32, use_func: bool, n: u32, n_ops: u32, text_vm: U64,
                st: ptr<function, EmitState>) -> U64 {
    if (id >= n) { (*st).bad_id = true; return U64(0u, 0u); }
    var o = block_first_at(id);
    if (use_func) { o = func_first_at(id); }
    if (o >= n_ops) { (*st).bad_id = true; return U64(0u, 0u); }
    return u64_add(text_vm, u64_from32(op_byte_off_at(o)));
}

fn x86_src_value(src: u32, op: X86Op, counts: vec4<u32>, st: ptr<function, EmitState>) -> U64 {
    let id = src & 15u;
    var v = U64(0u, 0u);
    let text_vm = l_u64(LF_TEXT_VM);
    switch (id) {
        case S_D: { v = u64_from32(op.d); }
        case S_A: { v = u64_from32(op.a); }
        case S_B: { v = u64_from32(op.b); }
        case S_IMM64: { v = U64(op.a, op.b); }
        case S_BLOCK_A: { v = x86_first_vm(op.a, false, counts.z, counts.x, text_vm, st); }
        case S_BLOCK_B: { v = x86_first_vm(op.b, false, counts.z, counts.x, text_vm, st); }
        case S_BLOCK_D: { v = x86_first_vm(op.d, false, counts.z, counts.x, text_vm, st); }
        case S_FUNC_A: { v = x86_first_vm(op.a, true, counts.y, counts.x, text_vm, st); }
        case S_DATA_A: { v = u64_add32(l_u64(LF_DATA_VM), op.a); }
        case S_RODATA_A: { v = u64_add32(l_u64(LF_RODATA_VM), op.a); }
        case S_GOT_A: { v = u64_add(l_u64(LF_GOT_VM), u64_shl(u64_from32(op.a), 3u)); }
        case S_TVAR_A: {
            let base = u64_add(l_u64(LF_DATA_VM), l_u64(LF_TVARS_REL));
            v = u64_add(base, u64_mul32(u64_from32(op.a), 24u));
        }
        default: {}
    }
    return u64_add(v, x86_plus_addend((src >> 4u) & 15u));
}

fn store_u32_le(out_pos: u32, u: u32) {
    store_code_byte(out_pos, u & 0xFFu);
    store_code_byte(out_pos + 1u, (u >> 8u) & 0xFFu);
    store_code_byte(out_pos + 2u, (u >> 16u) & 0xFFu);
    store_code_byte(out_pos + 3u, (u >> 24u) & 0xFFu);
}

@compute @workgroup_size(256)
fn x86_emit(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let n_ops = counts_at(0u);
    let strip_flag = counts_at(3u);
    let gid = base_gid_val() + gid3.x;
    if (gid >= n_ops) { return; }
    if ((strip_flag & 1u) != 0u && ((live_word(gid >> 5u) >> (gid & 31u)) & 1u) == 0u) { return; }
    let op = load_x86_op(gid);
    let id = x86_stencil_id(op);
    if (id == X86_NO_STENCIL) {
        status_max(0u, gid + 1u);
        return;
    }
    let b0 = op_byte_off_at(gid);
    let pc0 = u64_add(l_u64(LF_TEXT_VM), u64_from32(b0));
    let counts4 = vec4<u32>(counts_at(0u), counts_at(1u), counts_at(2u), counts_at(3u));
    var st = EmitState(b0, 0u, true, false, false);
    if (x86_try_direct(op, true, pc0, counts4, &st)) {
        if (st.bad_id) { status_max(2u, gid + 1u); }
        if (st.bad) { status_max(1u, gid + 1u); }
        return;
    }
    var pos = 0u;

    // 1. Pre-stencil register-cache operand syncs.
    let ra = x86_cache_reg(x86_unpack_ca(op.flags));
    if (ra != 0xFFu) {
        let sw = x86_ca_slot_width(op);
        if (sw.y != 0u) { pos = pos + x86_emit_st_rsp(b0 + pos, ra, sw.y, sw.x); }
    }
    let rb = x86_cache_reg(x86_unpack_cb(op.flags));
    if (rb != 0xFFu) {
        let sw = x86_cb_slot_width(op);
        if (sw.y != 0u) { pos = pos + x86_emit_st_rsp(b0 + pos, rb, sw.y, sw.x); }
    }
    let rd = x86_cache_reg(x86_unpack_fd(op.flags));
    if (rd != 0xFFu && op.code == OP_STORE_IDX) {
        pos = pos + x86_emit_st_rsp(b0 + pos, rd, 8u, op.b);
    }

    // 2. Stencil body copy + hole patching.
    let byte_off = meta_at(2u * id);
    let w1 = meta_at(2u * id + 1u);
    let n_bytes = w1 & 0xFFu;
    let n_holes = (w1 >> 8u) & 0xFFu;
    let hole_off = w1 >> 16u;
    let body_start = pos;
    for (var i = 0u; i < n_bytes; i = i + 1u) {
        store_code_byte(b0 + body_start + i, sbyte_at(byte_off + i));
    }
    for (var h = 0u; h < n_holes; h = h + 1u) {
        let packed = holes_at(hole_off + h);
        let hoff = packed & 0xFFu;
        let kind = (packed >> 8u) & 0xFFu;
        let src = (packed >> 16u) & 0xFFu;
        let v = x86_src_value(src, op, counts4, &st);
        let at = body_start + hoff;
        if (kind == XK_DISP32) {
            store_u32_le(b0 + at, v.lo);
        } else if (kind == XK_IMM64) {
            for (var k = 0u; k < 8u; k = k + 1u) {
                store_code_byte(b0 + at + k, u64_shr(v, 8u * k).lo & 0xFFu);
            }
        } else if (kind == XK_REL32) {
            let pc_next = u64_add32(u64_add32(pc0, at), 4u);
            let rel = u64_sub(v, pc_next);
            if (!u64_in_i32(rel)) { st.bad = true; }
            store_u32_le(b0 + at, rel.lo);
        } else if (kind == XK_IMM8) {
            store_code_byte(b0 + at, v.lo & 0xFFu);
        }
    }
    pos = pos + n_bytes;

    // 3. Post-stencil register-cache destination mirror.
    if (rd != 0xFFu && op.code != OP_STORE_IDX) {
        let fw = x86_fd_src_width(op);
        if (fw.x != 0xFFu) { pos = pos + x86_emit_mov_from_reg(b0 + pos, rd, fw.x, fw.y); }
    }

    if (st.bad_id) { status_max(2u, gid + 1u); }
    if (st.bad) { status_max(1u, gid + 1u); }
}
