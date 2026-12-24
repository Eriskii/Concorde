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
@group(0) @binding(12) var<storage, read> far_bits: array<u32>;
@group(0) @binding(13) var<storage, read> raw_a64: array<u32>;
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
fn raw_a64_len_val() -> u32 { return base_gid_buf[(wgpu_off[11] >> 2u) + 1u]; }
fn far_bits_word(i: u32) -> u32 { return far_bits[(wgpu_off[12] >> 2u) + i]; }
fn raw_a64_at(idx: u32) -> u32 { return raw_a64[(wgpu_off[13] >> 2u) + idx]; }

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
        case K_B19: {
            let rel = u64_sar(u64_sub(v, pc), 2u);
            if (!u64_in_i19(rel)) { *bad = true; }
            return w | ((rel.lo & 0x7FFFFu) << 5u);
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
    let strip = (flags & 1u) != 0u;
    if (strip && ((live_word(gid >> 5u) >> (gid & 31u)) & 1u) == 0u) { return; }
    var op = load_op(gid);
    if (is_fallthrough_br(op, gid, n_ops, n_blocks, strip)) { return; }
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
    let w0 = op_off_at(gid);
    let out_base = u64_shr(l_u64(LF_TEXT_OFF), 2u).lo + w0;
    let text_vm = l_u64(LF_TEXT_VM);
    let pc0 = u64_add(text_vm, u64_shl(u64_from32(w0), 2u));
    var bad = false;
    var bad_id = false;

    if (op.code == OP_CONST) {
        if (const_zero_store(op)) {
            var s = 3u;
            if (op.ty == 0u) { s = 0u; }
            else if (op.ty == 1u) { s = 1u; }
            else if (op.ty == 2u || op.ty == 5u) { s = 2u; }
            if ((op.d & ((1u << s) - 1u)) != 0u || (op.d >> s) >= 4096u) { bad = true; }
            file_set(out_base, 0x390003FFu | (s << 30u) | ((op.d >> s) << 10u));
        } else {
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
            if (direct_rd != 0u) {
                if ((op.flags & 0x1000u) == 0u) {
                    var s = 3u;
                    if (op.ty == 0u) { s = 0u; }
                    else if (op.ty == 1u) { s = 1u; }
                    else if (op.ty == 2u || op.ty == 5u) { s = 2u; }
                    if ((op.d & ((1u << s) - 1u)) != 0u || (op.d >> s) >= 4096u) { bad = true; }
                    file_set(out_base + n, 0x390003E0u | (s << 30u) | ((op.d >> s) << 10u) | direct_rd);
                }
            } else {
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
        }
    } else if (op.code == OP_COPYN || op.code == OP_MEMCPY) {
        let fk = copyn_fast_kind(op);
        if (fk == 1u || fk == 2u || fk == 7u || fk == 8u) {
            var s = 3u;
            if (fk == 7u) { s = 0u; }
            else if (fk == 8u) { s = 1u; }
            else if (fk == 1u) { s = 2u; }
            file_set(out_base, 0x394003E0u | (s << 30u) | ((op.a >> s) << 10u));
            file_set(out_base + 1u, 0x390003E0u | (s << 30u) | ((op.d >> s) << 10u));
        } else if (fk == 3u) {
            file_set(out_base, 0x3DC003E0u | ((op.a >> 4u) << 10u));
            file_set(out_base + 1u, 0x3D8003E0u | ((op.d >> 4u) << 10u));
        } else if (fk == 4u) {
            file_set(out_base, 0xA94007E0u | ((op.a >> 3u) << 15u));
            file_set(out_base + 1u, 0xA90007E0u | ((op.d >> 3u) << 15u));
        } else if (fk == 5u) {
            file_set(out_base, 0xA94007E0u | ((op.a >> 3u) << 15u));
            file_set(out_base + 1u, 0xF94003E2u | (((op.a + 16u) >> 3u) << 10u));
            file_set(out_base + 2u, 0xA90007E0u | ((op.d >> 3u) << 15u));
            file_set(out_base + 3u, 0xF90003E2u | (((op.d + 16u) >> 3u) << 10u));
        } else if (fk == 6u) {
            file_set(out_base, 0xAD4007E0u | ((op.a >> 4u) << 15u));
            file_set(out_base + 1u, 0xAD0007E0u | ((op.d >> 4u) << 15u));
        } else if (fk == 9u) {
            file_set(out_base, 0x794003E0u | ((op.a >> 1u) << 10u));
            file_set(out_base + 1u, 0x394003E1u | ((op.a + 2u) << 10u));
            file_set(out_base + 2u, 0x790003E0u | ((op.d >> 1u) << 10u));
            file_set(out_base + 3u, 0x390003E1u | ((op.d + 2u) << 10u));
        } else if (fk == 10u) {
            file_set(out_base, 0xF94003E0u | ((op.a >> 3u) << 10u));
            file_set(out_base + 1u, 0xB94003E1u | (((op.a + 8u) >> 2u) << 10u));
            file_set(out_base + 2u, 0xF90003E0u | ((op.d >> 3u) << 10u));
            file_set(out_base + 3u, 0xB90003E1u | (((op.d + 8u) >> 2u) << 10u));
        } else if (fk == 11u) {
            file_set(out_base, 0xA94007E0u | ((op.a >> 3u) << 15u));
            file_set(out_base + 1u, 0xA9400FE2u | (((op.a + 16u) >> 3u) << 15u));
            file_set(out_base + 2u, 0xA90007E0u | ((op.d >> 3u) << 15u));
            file_set(out_base + 3u, 0xA9000FE2u | (((op.d + 16u) >> 3u) << 15u));
        } else {
            let n = op.b;
            var dst_r = 9u;
            var src_r = 10u;
            var k = 0u;
            if (op.code == OP_COPYN) {
                if (op.a >= 4096u || op.d >= 4096u) { bad = true; }
                file_set(out_base, 0x910003E0u | (op.d << 10u) | 9u);
                file_set(out_base + 1u, 0x910003E0u | (op.a << 10u) | 10u);
                k = 2u;
            } else {
                if ((op.d & 7u) != 0u || (op.a & 7u) != 0u || op.d >= 32768u || op.a >= 32768u) { bad = true; }
                var can_prev_mc = false;
                if (gid > 0u) {
                    can_prev_mc = ((block_head_word(gid >> 5u) >> (gid & 31u)) & 1u) == 0u;
                    if (can_prev_mc && strip) {
                        can_prev_mc = ((live_word((gid - 1u) >> 5u) >> ((gid - 1u) & 31u)) & 1u) != 0u;
                    }
                }
                var mc_mask = 0u;
                if (can_prev_mc) {
                    let prev = load_op(gid - 1u);
                    mc_mask = can_forward_memcpy_mask(op_prod_kind(prev), prev, op);
                }
                if (mc_mask == 1u) {
                    dst_r = 0u;
                } else {
                    file_set(out_base + k, select(0xF9400000u | ((op.d >> 3u) << 10u) | (31u << 5u) | 9u,
                                                  0xAA0003E9u, mc_mask == 3u));
                    k = k + 1u;
                }
                if (mc_mask == 2u) {
                    src_r = 0u;
                } else {
                    file_set(out_base + k, select(0xF9400000u | ((op.a >> 3u) << 10u) | (31u << 5u) | 10u,
                                                  0xAA0003EAu, mc_mask == 3u));
                    k = k + 1u;
                }
            }
            var o = 0u;
            let q32 = n >> 5u;
            if (q32 >= 4u) {
                file_set(out_base + k, 0xD280000Bu | ((q32 & 0xFFFFu) << 5u));
                k = k + 1u;
                if (q32 >= 65536u) {
                    file_set(out_base + k, 0xF2A0000Bu | (((q32 >> 16u) & 0xFFFFu) << 5u));
                    k = k + 1u;
                }
                file_set(out_base + k, 0xACC10400u | (src_r << 5u));
                file_set(out_base + k + 1u, 0xAC810400u | (dst_r << 5u));
                file_set(out_base + k + 2u, 0xF100056Bu);
                file_set(out_base + k + 3u, 0x54FFFFA1u);
                k = k + 4u;
            } else {
                for (var i = 0u; i < q32; i = i + 1u) {
                    file_set(out_base + k, 0xACC10400u | (src_r << 5u));
                    file_set(out_base + k + 1u, 0xAC810400u | (dst_r << 5u));
                    k = k + 2u;
                }
            }
            if (((n >> 4u) & 1u) != 0u) {
                file_set(out_base + k, 0x3DC00000u | (src_r << 5u));
                file_set(out_base + k + 1u, 0x3D800000u | (dst_r << 5u));
                k = k + 2u;
                o = 16u;
            }
            var s = 3u;
            loop {
                if (((n >> s) & 1u) != 0u) {
                    let imm = (o >> s) & 0xFFFu;
                    if ((o >> s) >= 4096u) { bad = true; }
                    file_set(out_base + k, (0x39400001u | (s << 30u)) | (imm << 10u) | (src_r << 5u));
                    file_set(out_base + k + 1u, (0x39000001u | (s << 30u)) | (imm << 10u) | (dst_r << 5u));
                    k = k + 2u;
                    o = o + (1u << s);
                }
                if (s == 0u) { break; }
                s = s - 1u;
            }
        }
    } else if (op.code == OP_RAW_A64) {
        let sum = u64_add(u64_from32(op.a), u64_from32(op.b));
        if (!u64_le(sum, u64_from32(raw_a64_len_val()))) {
            bad_id = true;
        } else {
            for (var k = 0u; k < op.b; k = k + 1u) {
                file_set(out_base + k, raw_a64_at(op.a + k));
            }
        }
    } else {
        let id = stencil_id(op);
        if (id == NO_STENCIL) {
            status_max(0u, gid + 1u);
            return;
        }
        let drw = direct_reg_words(op, id);
        if (drw != NO_DIRECT) {
            let need_store = cache_reg(unpack_fd(op.flags)) != 0u
                && (op.flags & 0x1000u) == 0u && op.code != OP_STORE_IDX && op.code != OP_CALLIND;
            if (drw == 1u) {
                if (op.code == OP_JMPNZ || op.code == OP_JMPZ) {
                    let v = block_first_addr(op.b, n_blocks, n_ops, text_vm, &bad_id);
                    file_set(out_base, patch_word(direct_reg_word0(op), K_B19, v, pc0, &bad));
                } else if (need_store) {
                    file_set(out_base, direct_reg_store(op));
                } else {
                    file_set(out_base, direct_reg_word0(op));
                }
            } else if (drw == 2u) {
                if (op.code == OP_JMPNZ || op.code == OP_JMPZ) {
                    let v = block_first_addr(op.b, n_blocks, n_ops, text_vm, &bad_id);
                    file_set(out_base, direct_reg_word0(op));
                    file_set(out_base + 1u, patch_word(0x14000000u, K_B26, v, u64_add32(pc0, 4u), &bad));
                } else if (op.code >= OP_JMP_EQ && op.code <= OP_JMP_SLE) {
                    let v = block_first_addr(op.d, n_blocks, n_ops, text_vm, &bad_id);
                    file_set(out_base, direct_reg_word0(op));
                    file_set(out_base + 1u, patch_word(direct_reg_jmp_bcond_short(op.code), K_B19, v, u64_add32(pc0, 4u), &bad));
                } else if (op.code >= OP_ICMP_EQ && op.code <= OP_ICMP_SLE) {
                    file_set(out_base, direct_reg_word0(op));
                    file_set(out_base + 1u, direct_reg_icmp_cset(op));
                } else if (op.code == OP_SELECT) {
                    file_set(out_base, direct_reg_word0(op));
                    file_set(out_base + 1u, direct_reg_select_csel(op));
                } else {
                    file_set(out_base, direct_reg_word0(op));
                    file_set(out_base + 1u, direct_reg_store(op));
                }
            } else if (drw == 3u) {
                if (op.code >= OP_JMP_EQ && op.code <= OP_JMP_SLE) {
                    let v = block_first_addr(op.d, n_blocks, n_ops, text_vm, &bad_id);
                    file_set(out_base, direct_reg_word0(op));
                    file_set(out_base + 1u, direct_reg_jmp_bcond(op.code));
                    file_set(out_base + 2u, patch_word(0x14000000u, K_B26, v, u64_add32(pc0, 8u), &bad));
                } else if (op.code == OP_SELECT) {
                    file_set(out_base, direct_reg_word0(op));
                    file_set(out_base + 1u, direct_reg_select_csel(op));
                    file_set(out_base + 2u, direct_reg_store(op));
                } else {
                    file_set(out_base, direct_reg_word0(op));
                    file_set(out_base + 1u, direct_reg_icmp_cset(op));
                    file_set(out_base + 2u, direct_reg_store(op));
                }
            } else if (drw == 4u) {
                let s = op.ty;
                file_set(out_base, direct_reg_word0(op));
                file_set(out_base + 1u, direct_reg_ovf_cset(op.code));
                file_set(out_base + 2u, 0x390003E0u | (s << 30u) | ((op.d >> s) << 10u));
                file_set(out_base + 3u, 0x390003E3u | ((op.d + (1u << s)) << 10u));
            }
        } else {
            let info0 = blob_at(blob_at(3u) + 2u * id);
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
            var ra_p = 0u;
            var rb_p = 0u;
            if (!is_mem_x9) {
                ra_p = patch_ra_reg(op, info1);
                rb_p = patch_rb_reg(op, info1);
            }
            let fwd_w3 = !is_mem_x9 && ra_p == 0u && can_prev && can_forward_ovf_w3(prev_op, op);
            let fwd_x9_d = is_mem_x9 && x9_reg == 0u && prev_prod != 0u && can_fwd_x9_direct(op)
                && can_forward_x9_p(prev_prod, info1, prev_op, op);
            var skip_w0 = 0u;
            var skip_w1 = 0u;
            var skip_w2 = 0u;
            if (is_mem_x9) {
                skip_w0 = select(0u, 1u, x9_reg != 0u || fwd_x9_d);
                skip_w1 = select(0u, 1u,
                    store_val_cache_reg(op) != 0u || load_idx_cache_reg(op) != 0u
                    || (x9_reg != 0u && prev_prod != 0u && can_forward_store_val_p(prev_prod, prev_op, op)));
                skip_w2 = select(0u, 1u, store_idx_cache_reg(op) != 0u);
            } else {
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
            var mov_b = 0u;
            if (n_skip == 0u && prev_prod != 0u) {
                mov_b = forward_b_mov_p(prev_prod, info1, prev_op, op);
            }
            var fwd_x9 = false;
            if (n_skip == 0u && mov_b == 0u && prev_prod != 0u) {
                fwd_x9 = can_forward_x9_p(prev_prod, info1, prev_op, op);
            }
            let reps = cache_replacements(op, info1);
            let rep_w0 = reps.x;
            let rep_w1 = reps.y;
            let rep_w2 = reps.z;
            let nw = (info0 >> 16u) & 0xFFu;
            let end_w = nw - select(0u, 1u, skip_st);
            let nh = info0 >> 24u;
            let sw_base = blob_at(4u) + (info0 & 0xFFFFu);
            var body_len = 0u;
            if (mov_b != 0u) {
                file_set(out_base, mov_b);
                if (end_w >= 2u) {
                    file_set(out_base + 1u, select(blob_at(sw_base), rep_w0, rep_w0 != 0u));
                }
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
                var out_i = 0u;
                for (var wi = 0u; wi < end_w; wi = wi + 1u) {
                    if ((wi == 0u && skip_w0 != 0u) || (wi == 1u && skip_w1 != 0u)
                        || (wi == 2u && skip_w2 != 0u)) { continue; }
                    var word = blob_at(sw_base + wi);
                    if (wi == 0u && rep_w0 != 0u) { word = rep_w0; }
                    else if (wi == 1u && rep_w1 != 0u) { word = rep_w1; }
                    else if (wi == 2u && rep_w2 != 0u) { word = rep_w2; }
                    file_set(out_base + out_i, word);
                    out_i = out_i + 1u;
                }
                body_len = out_i;
            }
            let hs_base = blob_at(5u) + (info1 & 0xFFFFu);
            for (var i = 0u; i < nh; i = i + 1u) {
                let h = blob_at(hs_base + i);
                let wi = h & 0xFFu;
                if (wi >= end_w) { continue; }
                var do_patch = false;
                var dst_i = 0u;
                if (mov_b != 0u) {
                    if (!(end_w == 1u || wi == 1u || (wi == 0u && rep_w0 != 0u)
                          || (wi == 2u && rep_w2 != 0u))) {
                        do_patch = true;
                        dst_i = select(wi, 1u, wi == 0u);
                    }
                } else if (fwd_x9) {
                    if (!(wi == 0u || (wi == 1u && rep_w1 != 0u) || (wi == 2u && rep_w2 != 0u))) {
                        do_patch = true;
                        dst_i = wi;
                    }
                } else if (!((wi == 0u && (skip_w0 != 0u || rep_w0 != 0u))
                    || (wi == 1u && (skip_w1 != 0u || rep_w1 != 0u))
                    || (wi == 2u && (skip_w2 != 0u || rep_w2 != 0u)))) {
                    do_patch = true;
                    dst_i = wi - select(0u, skip_w0, wi > 0u)
                               - select(0u, skip_w1, wi > 1u)
                               - select(0u, skip_w2, wi > 2u);
                }
                if (do_patch) {
                    let kind = (h >> 8u) & 0xFFu;
                    let src = (h >> 16u) & 0xFFu;
                    let v = src_value(src, op, n_ops, n_funcs, n_blocks, text_vm, &bad_id);
                    let pc = u64_add(pc0, u64_shl(u64_from32(dst_i), 2u));
                    file_set(out_base + dst_i, patch_word(file_word(out_base + dst_i), kind, v, pc, &bad));
                }
            }
            if (is_mem_x9) {
                let rn_mask = ~0x3E0u;
                let rn_bits = x9_reg << 5u;
                if (op.code == OP_LOAD) {
                    if (skip_w0 != 0u) {
                        file_set(out_base, (file_word(out_base) & rn_mask) | rn_bits);
                        if (op.ty == 4u) {
                            file_set(out_base + 1u, (file_word(out_base + 1u) & rn_mask) | rn_bits);
                        }
                    }
                } else if (op.code == OP_LOAD_IDX) {
                    let rb_idx = load_idx_cache_reg(op);
                    let dst2 = 2u - skip_w0 - skip_w1;
                    if (skip_w0 != 0u) {
                        file_set(out_base + dst2, (file_word(out_base + dst2) & rn_mask) | rn_bits);
                    }
                    if (rb_idx != 0u) {
                        file_set(out_base + dst2,
                                 (file_word(out_base + dst2) & ~(31u << 16u)) | (rb_idx << 16u));
                    }
                } else if (op.code == OP_STORE) {
                    if (op.ty == 4u) {
                        if (x9_reg != 0u) {
                            file_set(out_base + 2u, (file_word(out_base + 2u) & rn_mask) | rn_bits);
                            file_set(out_base + 3u, (file_word(out_base + 3u) & rn_mask) | rn_bits);
                        }
                    } else {
                        let ra_st = store_val_cache_reg(op);
                        let dst2 = 2u - skip_w0 - skip_w1;
                        if (skip_w0 != 0u) {
                            file_set(out_base + dst2, (file_word(out_base + dst2) & rn_mask) | rn_bits);
                        }
                        if (ra_st != 0u) {
                            file_set(out_base + dst2, file_word(out_base + dst2) | ra_st);
                        } else if (fwd_x9_d) {
                            file_set(out_base, file_word(out_base) | 1u);
                            file_set(out_base + 1u, file_word(out_base + 1u) | 1u);
                        }
                    }
                } else if (op.code == OP_STORE_IDX) {
                    let ra_st = store_val_cache_reg(op);
                    let ri_st = store_idx_cache_reg(op);
                    let dst3 = 3u - n_skip;
                    if (skip_w0 != 0u) {
                        file_set(out_base + dst3, (file_word(out_base + dst3) & rn_mask) | rn_bits);
                    }
                    if (ri_st != 0u) {
                        file_set(out_base + dst3,
                                 (file_word(out_base + dst3) & ~(31u << 16u)) | (ri_st << 16u));
                    }
                    if (ra_st != 0u) {
                        file_set(out_base + body_len - 1u, file_word(out_base + body_len - 1u) | ra_st);
                    } else if (fwd_x9_d) {
                        file_set(out_base, file_word(out_base) | 1u);
                        file_set(out_base + body_len - 1u,
                                 file_word(out_base + body_len - 1u) | 1u);
                    }
                }
            } else if (ra_p != 0u || rb_p != 0u) {
                let op_wi = select(1u, 2u, ((info1 >> 22u) & 7u) != 0u);
                let op_dst = op_wi - skip_w0 - select(0u, skip_w1, op_wi > 1u);
                if (ra_p != 0u) {
                    if (((file_word(out_base + op_dst) >> 5u) & 31u) == 0u) {
                        file_set(out_base + op_dst, file_word(out_base + op_dst) | (ra_p << 5u));
                    } else {
                        file_set(out_base + op_dst, file_word(out_base + op_dst) | (ra_p << 16u));
                    }
                }
                if (rb_p != 0u) {
                    file_set(out_base + op_dst,
                             (file_word(out_base + op_dst) & ~(31u << 16u)) | (rb_p << 16u));
                }
            } else if (fwd_w3) {
                file_set(out_base, file_word(out_base) | 3u);
            }
            let patch_rd = mov_d != 0u && ((info1 >> 29u) & 1u) != 0u
                && select(body_len >= 2u, body_len >= 1u, skip_st);
            if (patch_rd) {
                let rd = cache_reg(unpack_fd(op.flags));
                file_set(out_base + body_len - 1u, file_word(out_base + body_len - 1u) | rd);
                if (!skip_st) {
                    file_set(out_base + body_len - 2u, file_word(out_base + body_len - 2u) | rd);
                }
            } else if (mov_d != 0u) {
                file_set(out_base + body_len, mov_d);
            }
        }
    }
    if (bad) { status_max(1u, gid + 1u); }
    if (bad_id) { status_max(2u, gid + 1u); }
}
