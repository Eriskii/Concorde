// Stage 2: copy the stencil of every op to its offset and patch the holes.
// Memory: `file` is the output executable (zero-copy mapped); text starts at byte `text_off`.

// status[0] = 1 + highest op with no stencil; status[1] = 1 + highest op whose value did not fit its field;
// status[2] = 1 + highest op naming a block or function that does not exist (an id past its table, or a first op past
// the ops): nothing is read past a table.

inline ulong plus_addend(uint p) {
    return (p == 1u) ? 1ul : (p == 2u) ? 2ul : (p == 3u) ? 4ul : (p == 4u) ? 8ul : 0ul;
}

// The address of the first op of entry `id` of `first` (a block or function table of `n` entries); a bad id sets
// `bad_id` and gives 0.
__attribute__((always_inline)) inline ulong first_addr(uint id, device const uint* first, uint n, device const uint* op_off, uint n_ops, ulong text_vm,
                        thread bool& bad_id) {
    if (id >= n) { bad_id = true; return 0ul; }
    uint o = first[id];
    if (o >= n_ops) { bad_id = true; return 0ul; }
    return text_vm + 4ul * op_off[o];
}

__attribute__((always_inline)) inline ulong src_value(uint src, Op op, device const uint* op_off, device const uint* block_first,
                       device const uint* func_first, device const ulong* L, uint3 counts, thread bool& bad_id) {
    uint id = src & 15u;
    ulong v = 0;
    ulong text_vm = L[LF_TEXT_VM];
    switch (id) {
        case S_D: v = op.d; break;
        case S_A: v = op.a; break;
        case S_B: v = op.b; break;
        case S_IMM64: v = ulong(op.a) | (ulong(op.b) << 32); break;
        case S_BLOCK_A: v = first_addr(op.a, block_first, counts.z, op_off, counts.x, text_vm, bad_id); break;
        case S_BLOCK_B: v = first_addr(op.b, block_first, counts.z, op_off, counts.x, text_vm, bad_id); break;
        case S_BLOCK_D: v = first_addr(op.d, block_first, counts.z, op_off, counts.x, text_vm, bad_id); break;
        case S_FUNC_A: v = first_addr(op.a, func_first, counts.y, op_off, counts.x, text_vm, bad_id); break;
        case S_DATA_A: v = L[LF_DATA_VM] + op.a; break;
        case S_RODATA_A: v = L[LF_RODATA_VM] + op.a; break;
        case S_GOT_A: v = L[LF_GOT_VM] + 8ul * op.a; break;
        case S_TVAR_A: v = L[LF_DATA_VM] + L[LF_TVARS_REL] + 24ul * op.a; break;
        default: break;
    }
    return v + plus_addend((src >> 4) & 15u);
}

__attribute__((always_inline)) inline uint patch_word(uint w, uint kind, ulong v, ulong pc, thread bool& bad) {
    if (kind >= K_LDST0 && kind <= K_LDST4) {
        uint s = kind - K_LDST0;
        if ((v & ((1ul << s) - 1ul)) != 0ul || (v >> s) >= 4096ul) bad = true;
        return w | uint((v >> s) & 0xFFFul) << 10;
    }
    switch (kind) {
        case K_ADD12: if (v >= 4096ul) bad = true; return w | uint(v & 0xFFFul) << 10;
        case K_ADD12_LO: return w | uint(v & 0xFFFul) << 10;
        case K_ADD12_HI: if ((v >> 24) != 0ul) bad = true; return w | uint((v >> 12) & 0xFFFul) << 10;
        case K_MOVW0: case K_MOVW0 + 1: case K_MOVW0 + 2: case K_MOVW3:
            return w | uint((v >> (16u * (kind - K_MOVW0))) & 0xFFFFul) << 5;
        case K_MOVW0_CHK: if (v >= 65536ul) bad = true; return w | uint(v & 0xFFFFul) << 5;
        case K_B26: {
            long rel = (long(v) - long(pc)) >> 2;
            if (rel < -(1l << 25) || rel >= (1l << 25)) bad = true;
            return w | uint(rel & 0x3FFFFFFl);
        }
        case K_B19: {
            long rel = (long(v) - long(pc)) >> 2;
            if (rel < -(1l << 18) || rel >= (1l << 18)) bad = true;
            return w | (uint(rel & 0x7FFFFl) << 5u);
        }
        case K_ADRP: {
            long pg = long(v >> 12) - long(pc >> 12);
            if (pg < -(1l << 20) || pg >= (1l << 20)) bad = true;
            return w | (uint(pg & 3l) << 29) | (uint((pg >> 2) & 0x7FFFFl) << 5);
        }
        case K_PAGEOFF0: return w | uint(v & 0xFFFul) << 10;
        case K_PAGEOFF3: return w | uint((v & 0xFFFul) >> 3) << 10;
        case K_WORD: return w | uint(v);
        default: return w;
    }
}

inline uint movw(uint base_x, uint base_w, bool wide, uint imm, uint hw) {
    return (wide ? base_x : base_w) | (hw << 21) | (imm << 5);
}

kernel void cg_emit(
    device const Op*    ops         [[buffer(0)]],
    device const uint*  op_off      [[buffer(1)]],
    device const uint*  blob        [[buffer(2)]],
    device const uint*  block_first [[buffer(3)]],
    device const uint*  func_first  [[buffer(4)]],
    device const ulong* L           [[buffer(5)]],
    device uint*        file        [[buffer(6)]],
    device atomic_uint* status      [[buffer(7)]],
    constant uint4&     counts      [[buffer(8)]],   // x = ops, y = functions, z = blocks, w = flags (bit 0: strip, bit 1: all_far, bit 2: sel_far)
    device const uint*  op_live     [[buffer(9)]],
    device const uint*  block_head  [[buffer(10)]],
    constant uint2&     extra       [[buffer(11)]],   // x = base_gid, y = raw_a64_len
    device const uint*  far_bits    [[buffer(12)]],
    device const uint*  raw_a64     [[buffer(13)]],
    uint tid [[thread_position_in_grid]]
) {
    uint gid = extra.x + tid;
    if (gid >= counts.x) return;
    if ((counts.w & 1u) != 0u && ((op_live[gid >> 5] >> (gid & 31u)) & 1u) == 0u) return;
    Op op = ops[gid];
    bool strip = (counts.w & 1u) != 0u;
    bool next_live = gid + 1u < counts.x
        && (!strip || ((op_live[(gid + 1u) >> 5] >> ((gid + 1u) & 31u)) & 1u) != 0u);
    if (is_fallthrough_br(ops, op, gid, counts.x, block_first, counts.z, op_live, strip)) {
        return;
    }
    op = with_short_branch(op, gid, counts.x, block_first, counts.z);
    bool is_far = ((counts.w & 2u) != 0u)
        || (((counts.w & 4u) != 0u) && (((far_bits[gid >> 5] >> (gid & 31u)) & 1u) != 0u));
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
    uint w0 = op_off[gid];
    device uint* out = file + (L[LF_TEXT_OFF] >> 2) + w0;
    ulong pc0 = L[LF_TEXT_VM] + 4ul * w0;
    bool bad = false, bad_id = false;

    if (op.code == OP_CONST) {
        if (const_zero_store(op)) {
            uint s = (op.ty == 0u) ? 0u : (op.ty == 1u) ? 1u : (op.ty == 2u || op.ty == 5u) ? 2u : 3u;
            if ((op.d & ((1u << s) - 1u)) != 0u || (op.d >> s) >= 4096u) bad = true;
            out[0] = 0x390003FFu | (s << 30u) | ((op.d >> s) << 10u);
        } else {
            uint count; bool neg, wide;
            const_plan(op, count, neg, wide);
            uint direct_rd = const_direct_reg(op);
            ulong v = const_value(op);
            uint nch = wide ? 4u : 2u;
            uint skip = neg ? 0xFFFFu : 0u;
            uint n = 0;
            for (uint k = 0; k < nch; k++) {
                uint c = uint((v >> (16u * k)) & 0xFFFFul);
                if (c == skip) continue;
                if (n == 0u) {
                    out[0] = (neg ? movw(0x92800000u, 0x12800000u, wide, (~c) & 0xFFFFu, k)
                                  : movw(0xD2800000u, 0x52800000u, wide, c, k)) | direct_rd;
                } else {
                    out[n] = movw(0xF2800000u, 0x72800000u, wide, c, k) | direct_rd;
                }
                n++;
            }
            if (n == 0u) {
                out[0] = (neg ? movw(0x92800000u, 0x12800000u, wide, 0u, 0u)
                              : movw(0xD2800000u, 0x52800000u, wide, 0u, 0u)) | direct_rd;
                n = 1u;
            }
            if (direct_rd != 0u) {
                if ((uint(op.flags) & 0x1000u) == 0u) {
                    uint s = (op.ty == 0u) ? 0u : (op.ty == 1u) ? 1u : (op.ty == 2u || op.ty == 5u) ? 2u : 3u;
                    if ((op.d & ((1u << s) - 1u)) != 0u || (op.d >> s) >= 4096u) bad = true;
                    out[n] = 0x390003E0u | (s << 30u) | ((op.d >> s) << 10u) | direct_rd;
                }
            } else {
                uint mov_d = fill_d_mov(blob, op);
                bool skip_st = (mov_d != 0u && (uint(op.flags) & 0x1000u) != 0u)
                    || (can_next && can_skip_store(blob, op, ops[gid + 1u]));
                if (!skip_st) {
                    uint s = (op.ty == 0u) ? 0u : (op.ty == 1u) ? 1u : (op.ty == 2u || op.ty == 5u) ? 2u : 3u;
                    if ((op.d & ((1u << s) - 1u)) != 0u || (op.d >> s) >= 4096u) bad = true;
                    out[n] = 0x39000000u | (s << 30) | ((op.d >> s) << 10) | (31u << 5);
                    n++;
                }
                if (mov_d != 0u) {
                    out[n] = mov_d;
                }
            }
        }
    } else if (op.code == OP_COPYN || op.code == OP_MEMCPY) {
        uint fk = copyn_fast_kind(op);
        if (fk == 1u || fk == 2u || fk == 7u || fk == 8u) {
            uint s = (fk == 7u) ? 0u : (fk == 8u) ? 1u : (fk == 1u) ? 2u : 3u;
            out[0] = 0x394003E0u | (s << 30u) | ((op.a >> s) << 10u);
            out[1] = 0x390003E0u | (s << 30u) | ((op.d >> s) << 10u);
        } else if (fk == 3u) {
            out[0] = 0x3DC003E0u | ((op.a >> 4u) << 10u);
            out[1] = 0x3D8003E0u | ((op.d >> 4u) << 10u);
        } else if (fk == 4u) {
            out[0] = 0xA94007E0u | ((op.a >> 3u) << 15u);
            out[1] = 0xA90007E0u | ((op.d >> 3u) << 15u);
        } else if (fk == 5u) {
            out[0] = 0xA94007E0u | ((op.a >> 3u) << 15u);
            out[1] = 0xF94003E2u | (((op.a + 16u) >> 3u) << 10u);
            out[2] = 0xA90007E0u | ((op.d >> 3u) << 15u);
            out[3] = 0xF90003E2u | (((op.d + 16u) >> 3u) << 10u);
        } else if (fk == 6u) {
            out[0] = 0xAD4007E0u | ((op.a >> 4u) << 15u);
            out[1] = 0xAD0007E0u | ((op.d >> 4u) << 15u);
        } else if (fk == 9u) {
            out[0] = 0x794003E0u | ((op.a >> 1u) << 10u);
            out[1] = 0x394003E1u | ((op.a + 2u) << 10u);
            out[2] = 0x790003E0u | ((op.d >> 1u) << 10u);
            out[3] = 0x390003E1u | ((op.d + 2u) << 10u);
        } else if (fk == 10u) {
            out[0] = 0xF94003E0u | ((op.a >> 3u) << 10u);
            out[1] = 0xB94003E1u | (((op.a + 8u) >> 2u) << 10u);
            out[2] = 0xF90003E0u | ((op.d >> 3u) << 10u);
            out[3] = 0xB90003E1u | (((op.d + 8u) >> 2u) << 10u);
        } else if (fk == 11u) {
            out[0] = 0xA94007E0u | ((op.a >> 3u) << 15u);
            out[1] = 0xA9400FE2u | (((op.a + 16u) >> 3u) << 15u);
            out[2] = 0xA90007E0u | ((op.d >> 3u) << 15u);
            out[3] = 0xA9000FE2u | (((op.d + 16u) >> 3u) << 15u);
        } else {
            uint n = op.b;
            uint dst_r = 9u, src_r = 10u, k = 0u;
            if (op.code == OP_COPYN) {
                if (op.a >= 4096u || op.d >= 4096u) bad = true;
                out[0] = 0x910003E0u | (op.d << 10) | 9u;   // add x9, sp, #d
                out[1] = 0x910003E0u | (op.a << 10) | 10u;  // add x10, sp, #a
                k = 2u;
            } else {
                if ((op.d & 7u) != 0u || (op.a & 7u) != 0u || op.d >= 32768u || op.a >= 32768u) bad = true;
                bool can_prev_mc = gid > 0u && ((block_head[gid >> 5] >> (gid & 31u)) & 1u) == 0u
                    && (!strip || ((op_live[(gid - 1u) >> 5] >> ((gid - 1u) & 31u)) & 1u) != 0u);
                uint mc_mask = can_prev_mc ? can_forward_memcpy_mask(op_prod_kind(blob, ops[gid - 1u]), ops[gid - 1u], op) : 0u;
                if (mc_mask == 1u) {
                    dst_r = 0u;
                } else {
                    out[k++] = (mc_mask == 3u) ? 0xAA0003E9u : (0xF9400000u | ((op.d >> 3) << 10) | (31u << 5) | 9u);
                }
                if (mc_mask == 2u) {
                    src_r = 0u;
                } else {
                    out[k++] = (mc_mask == 3u) ? 0xAA0003EAu : (0xF9400000u | ((op.a >> 3) << 10) | (31u << 5) | 10u);
                }
            }
            uint o = 0u;
            uint q32 = n >> 5;
            if (q32 >= 4u) {
                out[k++] = 0xD280000Bu | ((q32 & 0xFFFFu) << 5u);
                if (q32 >= 65536u) {
                    out[k++] = 0xF2A0000Bu | (((q32 >> 16) & 0xFFFFu) << 5u);
                }
                out[k++] = 0xACC10400u | (src_r << 5u); // ldp q0, q1, [src_r], #32
                out[k++] = 0xAC810400u | (dst_r << 5u); // stp q0, q1, [dst_r], #32
                out[k++] = 0xF100056Bu; // subs x11, x11, #1
                out[k++] = 0x54FFFFA1u; // b.ne -12
            } else {
                for (uint i = 0; i < q32; i++) {
                    out[k++] = 0xACC10400u | (src_r << 5u);
                    out[k++] = 0xAC810400u | (dst_r << 5u);
                }
            }
            if (((n >> 4) & 1u) != 0u) {
                out[k++] = 0x3DC00000u | (src_r << 5u); // ldr q0, [src_r]
                out[k++] = 0x3D800000u | (dst_r << 5u); // str q0, [dst_r]
                o = 16u;
            }
            for (uint s = 3; s != 0xFFFFFFFFu; s--) {
                if (((n >> s) & 1u) != 0u) {
                    uint imm = (o >> s) & 0xFFFu;
                    if ((o >> s) >= 4096u) bad = true;
                    out[k++] = (0x39400001u | (s << 30)) | (imm << 10) | (src_r << 5u);  // ldr{b,h,w,x} r1, [src_r, #o]
                    out[k++] = (0x39000001u | (s << 30)) | (imm << 10) | (dst_r << 5u);  // str r1, [dst_r, #o]
                    o += 1u << s;
                }
            }
        }
    } else if (op.code == OP_RAW_A64) {
        if (ulong(op.a) + ulong(op.b) > ulong(extra.y)) {
            bad_id = true;
        } else {
            for (uint k = 0u; k < op.b; k++) {
                out[k] = raw_a64[op.a + k];
            }
        }
    } else {
        uint id = stencil_id(blob, op);
        if (id == NO_STENCIL) {
            atomic_fetch_max_explicit(&status[0], gid + 1u, memory_order_relaxed);
            return;
        }
        uint drw = direct_reg_words(op, id);
        if (drw != NO_DIRECT) {
            bool need_store = cache_reg(unpack_fd(uint(op.flags))) != 0u
                && (uint(op.flags) & 0x1000u) == 0u
                && op.code != OP_STORE_IDX
                && op.code != OP_CALLIND;
            if (drw == 1u) {
                if (op.code == OP_JMPNZ || op.code == OP_JMPZ) {
                    ulong v = first_addr(op.b, block_first, counts.z, op_off, counts.x, L[LF_TEXT_VM], bad_id);
                    out[0] = patch_word(direct_reg_word0(op), K_B19, v, pc0, bad);
                } else if (need_store) {
                    out[0] = direct_reg_store(op);
                } else {
                    out[0] = direct_reg_word0(op);
                }
            } else if (drw == 2u) {
                if (op.code == OP_JMPNZ || op.code == OP_JMPZ) {
                    ulong v = first_addr(op.b, block_first, counts.z, op_off, counts.x, L[LF_TEXT_VM], bad_id);
                    out[0] = direct_reg_word0(op);
                    out[1] = patch_word(0x14000000u, K_B26, v, pc0 + 4ul, bad);
                } else if (op.code >= OP_JMP_EQ && op.code <= OP_JMP_SLE) {
                    ulong v = first_addr(op.d, block_first, counts.z, op_off, counts.x, L[LF_TEXT_VM], bad_id);
                    out[0] = direct_reg_word0(op);
                    out[1] = patch_word(direct_reg_jmp_bcond_short(op.code), K_B19, v, pc0 + 4ul, bad);
                } else if (op.code >= OP_ICMP_EQ && op.code <= OP_ICMP_SLE) {
                    out[0] = direct_reg_word0(op);
                    out[1] = direct_reg_icmp_cset(op);
                } else if (op.code == OP_SELECT) {
                    out[0] = direct_reg_word0(op);
                    out[1] = direct_reg_select_csel(op);
                } else {
                    out[0] = direct_reg_word0(op);
                    out[1] = direct_reg_store(op);
                }
            } else if (drw == 3u) {
                if (op.code >= OP_JMP_EQ && op.code <= OP_JMP_SLE) {
                    ulong v = first_addr(op.d, block_first, counts.z, op_off, counts.x, L[LF_TEXT_VM], bad_id);
                    out[0] = direct_reg_word0(op);
                    out[1] = direct_reg_jmp_bcond(op.code);
                    out[2] = patch_word(0x14000000u, K_B26, v, pc0 + 8ul, bad);
                } else if (op.code == OP_SELECT) {
                    out[0] = direct_reg_word0(op);
                    out[1] = direct_reg_select_csel(op);
                    out[2] = direct_reg_store(op);
                } else {
                    out[0] = direct_reg_word0(op);
                    out[1] = direct_reg_icmp_cset(op);
                    out[2] = direct_reg_store(op);
                }
            } else if (drw == 4u) {
                uint s = uint(op.ty);
                out[0] = direct_reg_word0(op);
                out[1] = direct_reg_ovf_cset(op.code);
                out[2] = 0x390003E0u | (s << 30u) | ((op.d >> s) << 10u);
                out[3] = 0x390003E3u | ((op.d + (1u << s)) << 10u);
            }
        } else {
            uint info0 = blob[blob[3] + 2u * id];
            uint info1 = blob[blob[3] + 2u * id + 1u];
            bool can_prev = gid > 0u && ((block_head[gid >> 5] >> (gid & 31u)) & 1u) == 0u
                && (!strip || ((op_live[(gid - 1u) >> 5] >> ((gid - 1u) & 31u)) & 1u) != 0u);
            uint prev_prod = can_prev ? op_prod_kind(blob, ops[gid - 1u]) : 0u;
            bool is_mem_x9 = op.code == OP_LOAD || op.code == OP_LOAD_IDX || op.code == OP_STORE || op.code == OP_STORE_IDX;
            uint x9_reg = skip_x9_base_reg(op);
            uint ra_p = is_mem_x9 ? 0u : patch_ra_reg(op, info1);
            uint rb_p = is_mem_x9 ? 0u : patch_rb_reg(op, info1);
            bool fwd_w3 = (!is_mem_x9) && (ra_p == 0u) && can_prev && can_forward_ovf_w3(ops[gid - 1u], op);
            bool fwd_x9_d = is_mem_x9 && (x9_reg == 0u) && (prev_prod != 0u) && can_fwd_x9_direct(op)
                && can_forward_x9_p(prev_prod, info1, ops[gid - 1u], op);
            uint skip_w0, skip_w1, skip_w2;
            if (is_mem_x9) {
                skip_w0 = (x9_reg != 0u || fwd_x9_d) ? 1u : 0u;
                skip_w1 = (store_val_cache_reg(op) != 0u || load_idx_cache_reg(op) != 0u
                    || (x9_reg != 0u && prev_prod != 0u && can_forward_store_val_p(prev_prod, ops[gid - 1u], op))) ? 1u : 0u;
                skip_w2 = (store_idx_cache_reg(op) != 0u) ? 1u : 0u;
            } else {
                skip_w0 = ((ra_p != 0u) || fwd_w3 || (prev_prod != 0u && can_forward_p(prev_prod, info1, ops[gid - 1u], op))) ? 1u : 0u;
                skip_w1 = (rb_p != 0u) ? 1u : 0u;
                skip_w2 = 0u;
            }
            uint n_skip = skip_w0 + skip_w1 + skip_w2;
            uint mov_d = fill_d_mov(blob, op);
            uint skip_st = ((mov_d != 0u && (uint(op.flags) & 0x1000u) != 0u)
                || (can_next && can_skip_store(blob, op, ops[gid + 1u]))) ? 1u : 0u;
            uint mov_b = (n_skip == 0u && prev_prod != 0u) ? forward_b_mov_p(prev_prod, info1, ops[gid - 1u], op) : 0u;
            bool fwd_x9 = (n_skip == 0u && mov_b == 0u && prev_prod != 0u) && can_forward_x9_p(prev_prod, info1, ops[gid - 1u], op);
            uint3 reps = cache_replacements(op, info1);
            uint rep_w0 = reps.x;
            uint rep_w1 = reps.y;
            uint rep_w2 = reps.z;
            uint nw = (info0 >> 16) & 0xFFu;
            uint end_w = nw - skip_st;
            uint nh = info0 >> 24;
            device const uint* sw = blob + blob[4] + (info0 & 0xFFFFu);
            uint body_len;
            if (mov_b != 0u) {
                out[0] = mov_b;
                if (end_w >= 2u) {
                    out[1] = (rep_w0 != 0u) ? rep_w0 : sw[0];
                }
                if (end_w >= 3u) {
                    out[2] = (rep_w2 != 0u) ? rep_w2 : sw[2];
                }
                for (uint i = 3u; i < end_w; i++) out[i] = sw[i];
                body_len = end_w;
            } else if (fwd_x9) {
                out[0] = 0xAA0003E9u;
                if (end_w >= 2u) {
                    out[1] = (rep_w1 != 0u) ? rep_w1 : sw[1];
                }
                if (end_w >= 3u) {
                    out[2] = (rep_w2 != 0u) ? rep_w2 : sw[2];
                }
                for (uint i = 3u; i < end_w; i++) out[i] = sw[i];
                body_len = end_w;
            } else {
                uint out_i = 0u;
                for (uint wi = 0u; wi < end_w; wi++) {
                    if ((wi == 0u && skip_w0 != 0u) || (wi == 1u && skip_w1 != 0u) || (wi == 2u && skip_w2 != 0u)) continue;
                    out[out_i++] = (wi == 0u && rep_w0 != 0u) ? rep_w0
                                 : (wi == 1u && rep_w1 != 0u) ? rep_w1
                                 : (wi == 2u && rep_w2 != 0u) ? rep_w2 : sw[wi];
                }
                body_len = out_i;
            }
            device const uint* hs = blob + blob[5] + (info1 & 0xFFFFu);
            for (uint i = 0; i < nh; i++) {
                uint h = hs[i];
                uint wi = h & 0xFFu;
                if (wi >= end_w) continue;
                uint dst_i;
                if (mov_b != 0u) {
                    if (end_w == 1u || wi == 1u || (wi == 0u && rep_w0 != 0u) || (wi == 2u && rep_w2 != 0u)) continue;
                    dst_i = (wi == 0u) ? 1u : wi;
                } else if (fwd_x9) {
                    if (wi == 0u || (wi == 1u && rep_w1 != 0u) || (wi == 2u && rep_w2 != 0u)) continue;
                    dst_i = wi;
                } else {
                    if ((wi == 0u && (skip_w0 != 0u || rep_w0 != 0u))
                        || (wi == 1u && (skip_w1 != 0u || rep_w1 != 0u))
                        || (wi == 2u && (skip_w2 != 0u || rep_w2 != 0u))) continue;
                    dst_i = wi - ((wi > 0u) ? skip_w0 : 0u) - ((wi > 1u) ? skip_w1 : 0u) - ((wi > 2u) ? skip_w2 : 0u);
                }
                uint kind = (h >> 8) & 0xFFu;
                uint src = (h >> 16) & 0xFFu;
                ulong v = src_value(src, op, op_off, block_first, func_first, L, counts.xyz, bad_id);
                out[dst_i] = patch_word(out[dst_i], kind, v, pc0 + 4ul * dst_i, bad);
            }
            if (is_mem_x9) {
                uint rn_mask = ~0x3E0u;
                uint base_r = (x9_reg != 0u) ? x9_reg : 0u;
                uint rn_bits = base_r << 5u;
                if (op.code == OP_LOAD) {
                    if (skip_w0 != 0u) {
                        out[0] = (out[0] & rn_mask) | rn_bits;
                        if (op.ty == 4u) out[1] = (out[1] & rn_mask) | rn_bits;
                    }
                } else if (op.code == OP_LOAD_IDX) {
                    uint rb_idx = load_idx_cache_reg(op);
                    uint dst2 = 2u - skip_w0 - skip_w1;
                    if (skip_w0 != 0u) out[dst2] = (out[dst2] & rn_mask) | rn_bits;
                    if (rb_idx != 0u) out[dst2] = (out[dst2] & ~(31u << 16u)) | (rb_idx << 16u);
                } else if (op.code == OP_STORE) {
                    if (op.ty == 4u) {
                        if (x9_reg != 0u) {
                            out[2] = (out[2] & rn_mask) | rn_bits;
                            out[3] = (out[3] & rn_mask) | rn_bits;
                        }
                    } else {
                        uint ra_st = store_val_cache_reg(op);
                        uint dst2 = 2u - skip_w0 - skip_w1;
                        if (skip_w0 != 0u) out[dst2] = (out[dst2] & rn_mask) | rn_bits;
                        if (ra_st != 0u) {
                            out[dst2] |= ra_st;
                        } else if (fwd_x9_d) {
                            out[0] |= 1u;
                            out[1] |= 1u;
                        }
                    }
                } else if (op.code == OP_STORE_IDX) {
                    uint ra_st = store_val_cache_reg(op);
                    uint ri_st = store_idx_cache_reg(op);
                    uint dst3 = 3u - n_skip;
                    if (skip_w0 != 0u) out[dst3] = (out[dst3] & rn_mask) | rn_bits;
                    if (ri_st != 0u) out[dst3] = (out[dst3] & ~(31u << 16u)) | (ri_st << 16u);
                    if (ra_st != 0u) {
                        out[body_len - 1u] |= ra_st;
                    } else if (fwd_x9_d) {
                        out[0] |= 1u;
                        out[body_len - 1u] |= 1u;
                    }
                }
            } else if (ra_p != 0u || rb_p != 0u) {
                uint op_wi = (((info1 >> 22u) & 7u) != 0u) ? 2u : 1u;
                uint op_dst = op_wi - skip_w0 - ((op_wi > 1u) ? skip_w1 : 0u);
                if (ra_p != 0u) {
                    if (((out[op_dst] >> 5u) & 31u) == 0u) {
                        out[op_dst] |= (ra_p << 5u);
                    } else {
                        out[op_dst] |= (ra_p << 16u);
                    }
                }
                if (rb_p != 0u) out[op_dst] = (out[op_dst] & ~(31u << 16u)) | (rb_p << 16u);
            } else if (fwd_w3) {
                out[0] |= 3u;
            }
            bool patch_rd = (mov_d != 0u) && (((info1 >> 29u) & 1u) != 0u)
                && ((skip_st != 0u) ? (body_len >= 1u) : (body_len >= 2u));
            if (patch_rd) {
                uint rd = cache_reg(unpack_fd(uint(op.flags)));
                out[body_len - 1u] |= rd;
                if (skip_st == 0u) {
                    out[body_len - 2u] |= rd;
                }
            } else if (mov_d != 0u) {
                out[body_len] = mov_d;
            }
        }
    }
    if (bad) {
        atomic_fetch_max_explicit(&status[1], gid + 1u, memory_order_relaxed);
    }
    if (bad_id) {
        atomic_fetch_max_explicit(&status[2], gid + 1u, memory_order_relaxed);
    }
}
