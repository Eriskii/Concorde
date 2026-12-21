// WGSL port of shaders/cg_emit.metal (Stage 2: copy stencils to their offsets and patch holes).

@group(0) @binding(0) var<storage, read> ops: array<u32>;
@group(0) @binding(1) var<storage, read> op_off: array<u32>;
@group(0) @binding(2) var<storage, read> blob: array<u32>;
@group(0) @binding(3) var<storage, read> block_first: array<u32>;
@group(0) @binding(4) var<storage, read> func_first: array<u32>;
@group(0) @binding(5) var<storage, read> L_buf: array<u32>;
@group(0) @binding(6) var<storage, read_write> file: array<u32>;
@group(0) @binding(7) var<storage, read_write> status: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read> counts_buf: array<u32>;
@group(0) @binding(9) var<storage, read> op_live: array<u32>;
@group(0) @binding(10) var<storage, read> block_head: array<u32>;
@group(0) @binding(11) var<storage, read> base_gid_buf: array<u32>;
@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;

fn ops_word(idx: u32) -> u32 { return ops[(wgpu_off[0] >> 2u) + idx]; }
fn op_off_at(idx: u32) -> u32 { return op_off[(wgpu_off[1] >> 2u) + idx]; }
fn blob_at(idx: u32) -> u32 { return blob[(wgpu_off[2] >> 2u) + idx]; }
fn block_first_at(idx: u32) -> u32 { return block_first[(wgpu_off[3] >> 2u) + idx]; }
fn func_first_at(idx: u32) -> u32 { return func_first[(wgpu_off[4] >> 2u) + idx]; }
fn l_u64(idx: u32) -> U64 {
    let b = (wgpu_off[5] >> 2u) + 2u * idx;
    return U64(L_buf[b], L_buf[b + 1u]);
}
fn file_word(idx: u32) -> u32 { return file[(wgpu_off[6] >> 2u) + idx]; }
fn file_set(idx: u32, v: u32) { file[(wgpu_off[6] >> 2u) + idx] = v; }
fn status_max(idx: u32, v: u32) { atomicMax(&status[(wgpu_off[7] >> 2u) + idx], v); }
fn counts_at(i: u32) -> u32 { return counts_buf[(wgpu_off[8] >> 2u) + i]; }
fn live_word(i: u32) -> u32 { return op_live[(wgpu_off[9] >> 2u) + i]; }
fn block_head_word(i: u32) -> u32 { return block_head[(wgpu_off[10] >> 2u) + i]; }
fn base_gid_val() -> u32 { return base_gid_buf[wgpu_off[11] >> 2u]; }

fn plus_addend(p: u32) -> U64 {
    if (p == 1u) { return U64(1u, 0u); }
    if (p == 2u) { return U64(2u, 0u); }
    if (p == 3u) { return U64(4u, 0u); }
    if (p == 4u) { return U64(8u, 0u); }
    return U64(0u, 0u);
}

fn block_first_addr(id: u32, n: u32, n_ops: u32, text_vm: U64, bad_id: ptr<function, bool>) -> U64 {
    if (id >= n) { *bad_id = true; return U64(0u, 0u); }
    let o = block_first_at(id);
    if (o >= n_ops) { *bad_id = true; return U64(0u, 0u); }
    return u64_add(text_vm, u64_shl(u64_from32(op_off_at(o)), 2u));
}

fn func_first_addr(id: u32, n: u32, n_ops: u32, text_vm: U64, bad_id: ptr<function, bool>) -> U64 {
    if (id >= n) { *bad_id = true; return U64(0u, 0u); }
    let o = func_first_at(id);
    if (o >= n_ops) { *bad_id = true; return U64(0u, 0u); }
    return u64_add(text_vm, u64_shl(u64_from32(op_off_at(o)), 2u));
}

fn src_value(src: u32, op: Op, n_ops: u32, n_funcs: u32, n_blocks: u32, text_vm: U64,
             bad_id: ptr<function, bool>) -> U64 {
    let id = src & 15u;
    var v = U64(0u, 0u);
    switch (id) {
        case S_D: { v = u64_from32(op.d); }
        case S_A: { v = u64_from32(op.a); }
        case S_B: { v = u64_from32(op.b); }
        case S_IMM64: { v = U64(op.a, op.b); }
        case S_BLOCK_A: { v = block_first_addr(op.a, n_blocks, n_ops, text_vm, bad_id); }
        case S_BLOCK_B: { v = block_first_addr(op.b, n_blocks, n_ops, text_vm, bad_id); }
        case S_BLOCK_D: { v = block_first_addr(op.d, n_blocks, n_ops, text_vm, bad_id); }
        case S_FUNC_A: { v = func_first_addr(op.a, n_funcs, n_ops, text_vm, bad_id); }
        case S_DATA_A: { v = u64_add32(l_u64(LF_DATA_VM), op.a); }
        case S_RODATA_A: { v = u64_add32(l_u64(LF_RODATA_VM), op.a); }
        case S_GOT_A: { v = u64_add(l_u64(LF_GOT_VM), u64_shl(u64_from32(op.a), 3u)); }
        case S_TVAR_A: {
            let base = u64_add(l_u64(LF_DATA_VM), l_u64(LF_TVARS_REL));
            v = u64_add(base, u64_mul32(u64_from32(op.a), 24u));
        }
        default: {}
    }
    return u64_add(v, plus_addend((src >> 4u) & 15u));
}

fn patch_word(w: u32, kind: u32, v: U64, pc: U64, bad: ptr<function, bool>) -> u32 {
    if (kind >= K_LDST0 && kind <= K_LDST4) {
        let s = kind - K_LDST0;
        if ((v.lo & ((1u << s) - 1u)) != 0u || v.hi != 0u) { *bad = true; }
        let shifted = u64_shr(v, s);
        if (shifted.hi != 0u || shifted.lo >= 4096u) { *bad = true; }
        return w | ((shifted.lo & 0xFFFu) << 10u);
    }
    switch (kind) {
        case K_ADD12: {
            if (!u64_lt_u32(v, 4096u)) { *bad = true; }
            return w | ((v.lo & 0xFFFu) << 10u);
        }
        case K_ADD12_LO: { return w | ((v.lo & 0xFFFu) << 10u); }
        case K_ADD12_HI: {
            if (u64_shr(v, 24u).lo != 0u || u64_shr(v, 24u).hi != 0u) { *bad = true; }
            return w | ((u64_shr(v, 12u).lo & 0xFFFu) << 10u);
        }
        case K_MOVW0, K_MOVW0 + 1u, K_MOVW0 + 2u, K_MOVW3: {
            let sh = 16u * (kind - K_MOVW0);
            return w | ((u64_shr(v, sh).lo & 0xFFFFu) << 5u);
        }
        case K_MOVW0_CHK: {
            if (!u64_lt_u32(v, 65536u)) { *bad = true; }
            return w | ((v.lo & 0xFFFFu) << 5u);
        }
        case K_B26: {
            let rel = u64_sar(u64_sub(v, pc), 2u);
            if (!u64_in_i26(rel)) { *bad = true; }
            return w | (rel.lo & 0x03FFFFFFu);
        }
        case K_ADRP: {
            let pg = u64_sub(u64_shr(v, 12u), u64_shr(pc, 12u));
            if (!u64_in_i21(pg)) { *bad = true; }
            return w | ((pg.lo & 3u) << 29u) | (((pg.lo >> 2u) & 0x7FFFFu) << 5u);
        }
        case K_PAGEOFF0: { return w | ((v.lo & 0xFFFu) << 10u); }
        case K_PAGEOFF3: { return w | (((v.lo & 0xFFFu) >> 3u) << 10u); }
        case K_WORD: { return w | v.lo; }
        default: { return w; }
    }
}

fn movw(base_x: u32, base_w: u32, wide: bool, imm: u32, hw: u32) -> u32 {
    return select(base_w, base_x, wide) | (hw << 21u) | (imm << 5u);
}

@compute @workgroup_size(256)
fn cg_emit(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let n_ops = counts_at(0u);
    let n_funcs = counts_at(1u);
    let n_blocks = counts_at(2u);
    let flags = counts_at(3u);
    let gid = base_gid_val() + gid3.x;
    if (gid >= n_ops) { return; }
    if ((flags & 1u) != 0u && ((live_word(gid >> 5u) >> (gid & 31u)) & 1u) == 0u) { return; }
    var op = load_op(gid);
    if ((flags & 2u) != 0u && (op.code == OP_CALL || op.code == OP_TAILCALL) && (op.flags & 7u) == 0u) {
        op.flags = op.flags | 1u;
    }
    var can_next = false;
    if (gid + 1u < n_ops) {
        can_next = ((block_head_word((gid + 1u) >> 5u) >> ((gid + 1u) & 31u)) & 1u) == 0u;
        if (can_next && (flags & 1u) != 0u) {
            can_next = ((live_word((gid + 1u) >> 5u) >> ((gid + 1u) & 31u)) & 1u) != 0u;
        }
    }
    let w0 = op_off_at(gid);
    let out_base = u64_shr(l_u64(LF_TEXT_OFF), 2u).lo + w0;
    let text_vm = l_u64(LF_TEXT_VM);
    let pc0 = u64_add(text_vm, u64_shl(u64_from32(w0), 2u));
    var bad = false;
    var bad_id = false;

    if (op.code == OP_CONST) {
        let plan = const_plan(op);
        let direct_rd = const_direct_reg(op);
        let v = const_value(op);
        let nch = select(2u, 4u, plan.wide);
        let skip = select(0u, 0xFFFFu, plan.neg);
        var n = 0u;
        for (var k = 0u; k < nch; k = k + 1u) {
            let c = u64_shr(v, 16u * k).lo & 0xFFFFu;
            if (c == skip) { continue; }
            if (n == 0u) {
                let mw = select(movw(0xD2800000u, 0x52800000u, plan.wide, c, k),
                                movw(0x92800000u, 0x12800000u, plan.wide, (~c) & 0xFFFFu, k), plan.neg);
                file_set(out_base, mw | direct_rd);
            } else {
                file_set(out_base + n, movw(0xF2800000u, 0x72800000u, plan.wide, c, k) | direct_rd);
            }
            n = n + 1u;
        }
        if (n == 0u) {
            let mw = select(movw(0xD2800000u, 0x52800000u, plan.wide, 0u, 0u),
                            movw(0x92800000u, 0x12800000u, plan.wide, 0u, 0u), plan.neg);
            file_set(out_base, mw | direct_rd);
            n = 1u;
        }
        if (direct_rd == 0u) {
            let mov_d = fill_d_mov(op);
            var skip_st = mov_d != 0u && (op.flags & 0x1000u) != 0u;
            if (!skip_st && can_next) {
                skip_st = can_skip_store(op, load_op(gid + 1u));
            }
            if (!skip_st) {
                var s = 3u;
                if (op.ty == 0u) { s = 0u; }
                else if (op.ty == 1u) { s = 1u; }
                else if (op.ty == 2u || op.ty == 5u) { s = 2u; }
                if ((op.d & ((1u << s) - 1u)) != 0u || (op.d >> s) >= 4096u) { bad = true; }
                file_set(out_base + n, 0x39000000u | (s << 30u) | ((op.d >> s) << 10u) | (31u << 5u));
                n = n + 1u;
            }
            if (mov_d != 0u) {
                file_set(out_base + n, mov_d);
            }
        }
    } else if (op.code == OP_COPYN || op.code == OP_MEMCPY) {
        let n = op.b;
        if (op.code == OP_COPYN) {
            if (op.a >= 4096u || op.d >= 4096u) { bad = true; }
            file_set(out_base, 0x910003E0u | (op.d << 10u) | 9u);
            file_set(out_base + 1u, 0x910003E0u | (op.a << 10u) | 10u);
        } else {
            if ((op.d & 7u) != 0u || (op.a & 7u) != 0u || op.d >= 32768u || op.a >= 32768u) { bad = true; }
            file_set(out_base, 0xF9400000u | ((op.d >> 3u) << 10u) | (31u << 5u) | 9u);
            file_set(out_base + 1u, 0xF9400000u | ((op.a >> 3u) << 10u) | (31u << 5u) | 10u);
        }
        var k = 2u;
        var o = 0u;
        let blocks = n >> 5u;
        for (var i = 0u; i < blocks; i = i + 1u) {
            file_set(out_base + k, 0xACC10540u);
            k = k + 1u;
            file_set(out_base + k, 0xAC810520u);
            k = k + 1u;
        }
        var s = 3u;
        loop {
            let cnt = select((n >> s) & 1u, (n >> 3u) & 3u, s == 3u);
            for (var i = 0u; i < cnt; i = i + 1u) {
                let imm = (o >> s) & 0xFFFu;
                if ((o >> s) >= 4096u) { bad = true; }
                file_set(out_base + k, (0x39400000u | (s << 30u)) | (imm << 10u) | (10u << 5u));
                k = k + 1u;
                file_set(out_base + k, (0x39000000u | (s << 30u)) | (imm << 10u) | (9u << 5u));
                k = k + 1u;
                o = o + (1u << s);
            }
            if (s == 0u) { break; }
            s = s - 1u;
        }
    } else {
        let id = stencil_id(op);
        if (id == NO_STENCIL) {
            status_max(0u, gid + 1u);
            return;
        }
        let drw = direct_reg_words(op, id);
        if (drw != NO_DIRECT) {
            if (drw == 1u) {
                file_set(out_base, direct_reg_word0(op));
            } else if (drw == 2u) {
                if (op.code == OP_JMPNZ || op.code == OP_JMPZ) {
                    let v = block_first_addr(op.b, n_blocks, n_ops, text_vm, &bad_id);
                    file_set(out_base, direct_reg_word0(op));
                    file_set(out_base + 1u, patch_word(0x14000000u, K_B26, v, u64_add32(pc0, 4u), &bad));
                } else {
                    file_set(out_base, direct_reg_word0(op));
                    file_set(out_base + 1u, direct_reg_icmp_cset(op));
                }
            } else if (drw == 3u) {
                let v = block_first_addr(op.d, n_blocks, n_ops, text_vm, &bad_id);
                file_set(out_base, direct_reg_word0(op));
                file_set(out_base + 1u, direct_reg_jmp_bcond(op.code));
                file_set(out_base + 2u, patch_word(0x14000000u, K_B26, v, u64_add32(pc0, 8u), &bad));
            } else if (drw == 4u) {
                let s = op.ty;
                file_set(out_base, direct_reg_word0(op));
                file_set(out_base + 1u, direct_reg_ovf_cset(op.code));
                file_set(out_base + 2u, 0x390003E0u | (s << 30u) | ((op.d >> s) << 10u));
                file_set(out_base + 3u, 0x390003E3u | ((op.d + (1u << s)) << 10u));
            }
        } else {
            var can_prev = false;
            if (gid > 0u) {
                can_prev = ((block_head_word(gid >> 5u) >> (gid & 31u)) & 1u) == 0u;
                if (can_prev && (flags & 1u) != 0u) {
                    can_prev = ((live_word((gid - 1u) >> 5u) >> ((gid - 1u) & 31u)) & 1u) != 0u;
                }
            }
            var skip = 0u;
            if (can_prev && can_forward(load_op(gid - 1u), op, id)) { skip = 1u; }
            let mov_d = fill_d_mov(op);
            var skip_st = 0u;
            if ((mov_d != 0u && (op.flags & 0x1000u) != 0u) || (can_next && can_skip_store(op, load_op(gid + 1u)))) {
                skip_st = 1u;
            }
            var mov_b = 0u;
            if (skip == 0u && can_prev) { mov_b = forward_b_mov(load_op(gid - 1u), op, id); }
            var fwd_x9 = false;
            if (skip == 0u && mov_b == 0u && can_prev) { fwd_x9 = can_forward_x9(load_op(gid - 1u), op, id); }
            let info0 = blob_at(blob_at(3u) + 2u * id);
            let info1 = blob_at(blob_at(3u) + 2u * id + 1u);
            let reps = cache_replacements(op, info1);
            let rep_w0 = reps.x;
            let rep_w1 = reps.y;
            let rep_w2 = reps.z;
            let nw = (info0 >> 16u) & 0xFFu;
            let end_w = nw - skip_st;
            let nh = info0 >> 24u;
            let sw_base = blob_at(4u) + (info0 & 0xFFFFu);
            var body_len = 0u;
            if (mov_b != 0u) {
                file_set(out_base, mov_b);
                file_set(out_base + 1u, select(blob_at(sw_base), rep_w0, rep_w0 != 0u));
                if (end_w >= 3u) {
                    file_set(out_base + 2u, select(blob_at(sw_base + 2u), rep_w2, rep_w2 != 0u));
                }
                for (var i = 3u; i < end_w; i = i + 1u) { file_set(out_base + i, blob_at(sw_base + i)); }
                body_len = end_w;
            } else if (fwd_x9) {
                file_set(out_base, 0xAA0003E9u);
                if (end_w >= 2u) {
                    file_set(out_base + 1u, select(blob_at(sw_base + 1u), rep_w1, rep_w1 != 0u));
                }
                if (end_w >= 3u) {
                    file_set(out_base + 2u, select(blob_at(sw_base + 2u), rep_w2, rep_w2 != 0u));
                }
                for (var i = 3u; i < end_w; i = i + 1u) { file_set(out_base + i, blob_at(sw_base + i)); }
                body_len = end_w;
            } else {
                for (var i = skip; i < end_w; i = i + 1u) {
                    file_set(out_base + i - skip, blob_at(sw_base + i));
                }
                if (skip == 0u) {
                    if (rep_w0 != 0u && end_w >= 1u) { file_set(out_base, rep_w0); }
                    if (rep_w1 != 0u && end_w >= 2u) { file_set(out_base + 1u, rep_w1); }
                    if (rep_w2 != 0u && end_w >= 3u) { file_set(out_base + 2u, rep_w2); }
                } else {
                    if (rep_w1 != 0u && end_w >= 2u) { file_set(out_base, rep_w1); }
                    if (rep_w2 != 0u && end_w >= 3u) { file_set(out_base + 1u, rep_w2); }
                }
                body_len = end_w - skip;
            }
            let hs_base = blob_at(5u) + (info1 & 0xFFFFu);
            for (var i = 0u; i < nh; i = i + 1u) {
                let h = blob_at(hs_base + i);
                let wi = h & 0xFFu;
                if (wi < end_w) {
                    var do_patch = false;
                    var dst_i = 0u;
                    if (mov_b != 0u) {
                        if (!(wi == 1u || (wi == 0u && rep_w0 != 0u) || (wi == 2u && rep_w2 != 0u))) {
                            do_patch = true;
                            dst_i = select(wi, 1u, wi == 0u);
                        }
                    } else if (fwd_x9) {
                        if (!(wi == 0u || (wi == 1u && rep_w1 != 0u) || (wi == 2u && rep_w2 != 0u))) {
                            do_patch = true;
                            dst_i = wi;
                        }
                    } else if (wi >= skip && !(wi == 0u && rep_w0 != 0u) && !(wi == 1u && rep_w1 != 0u) && !(wi == 2u && rep_w2 != 0u)) {
                        do_patch = true;
                        dst_i = wi - skip;
                    }
                    if (do_patch) {
                        let kind = (h >> 8u) & 0xFFu;
                        let src = (h >> 16u) & 0xFFu;
                        let v = src_value(src, op, n_ops, n_funcs, n_blocks, text_vm, &bad_id);
                        let pc = u64_add(pc0, u64_shl(u64_from32(dst_i), 2u));
                        file_set(out_base + dst_i, patch_word(file_word(out_base + dst_i), kind, v, pc, &bad));
                    }
                }
            }
            if (mov_d != 0u) {
                file_set(out_base + body_len, mov_d);
            }
        }
    }
    if (bad) { status_max(1u, gid + 1u); }
    if (bad_id) { status_max(2u, gid + 1u); }
}
