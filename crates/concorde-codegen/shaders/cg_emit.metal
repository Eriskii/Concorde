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
    constant uint&      base_gid    [[buffer(11)]],
    device const uint*  far_bits    [[buffer(12)]],
    uint tid [[thread_position_in_grid]]
) {
    uint gid = base_gid + tid;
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
    if (is_far && (op.code == OP_CALL || op.code == OP_TAILCALL) && (op.flags & 7u) == 0u) {
        op.flags |= 1u;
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
        if (is_copyn_16_fast(op)) {
            out[0] = 0xA94007E0u | ((op.a >> 3u) << 15u); // ldp x0, x1, [sp, #a]
            out[1] = 0xA90007E0u | ((op.d >> 3u) << 15u); // stp x0, x1, [sp, #d]
        } else {
            uint n = op.b;
            if (op.code == OP_COPYN) {
                if (op.a >= 4096u || op.d >= 4096u) bad = true;
                out[0] = 0x910003E0u | (op.d << 10) | 9u;   // add x9, sp, #d
                out[1] = 0x910003E0u | (op.a << 10) | 10u;  // add x10, sp, #a
            } else {
                if ((op.d & 7u) != 0u || (op.a & 7u) != 0u || op.d >= 32768u || op.a >= 32768u) bad = true;
                bool can_prev_mc = gid > 0u && ((block_head[gid >> 5] >> (gid & 31u)) & 1u) == 0u
                    && (!strip || ((op_live[(gid - 1u) >> 5] >> ((gid - 1u) & 31u)) & 1u) != 0u);
                uint mc_mask = can_prev_mc ? can_forward_memcpy_mask(op_prod_kind(blob, ops[gid - 1u]), ops[gid - 1u], op) : 0u;
                out[0] = ((mc_mask & 1u) != 0u) ? 0xAA0003E9u : (0xF9400000u | ((op.d >> 3) << 10) | (31u << 5) | 9u);
                out[1] = ((mc_mask & 2u) != 0u) ? 0xAA0003EAu : (0xF9400000u | ((op.a >> 3) << 10) | (31u << 5) | 10u);
            }
            uint k = 2u, o = 0u;
            uint q32 = n >> 5;
            if (q32 >= 4u) {
                out[k++] = 0xD280000Bu | ((q32 & 0xFFFFu) << 5u);
                if (q32 >= 65536u) {
                    out[k++] = 0xF2A0000Bu | (((q32 >> 16) & 0xFFFFu) << 5u);
                }
                out[k++] = 0xACC10540u; // ldp q0, q1, [x10], #32
                out[k++] = 0xAC810520u; // stp q0, q1, [x9], #32
                out[k++] = 0xF100056Bu; // subs x11, x11, #1
                out[k++] = 0x54FFFFA1u; // b.ne -12
            } else {
                for (uint i = 0; i < q32; i++) {
                    out[k++] = 0xACC10540u;
                    out[k++] = 0xAC810520u;
                }
            }
            if (((n >> 4) & 1u) != 0u) {
                out[k++] = 0x3DC00140u; // ldr q0, [x10]
                out[k++] = 0x3D800120u; // str q0, [x9]
                o = 16u;
            }
            for (uint s = 3; s != 0xFFFFFFFFu; s--) {
                if (((n >> s) & 1u) != 0u) {
                    uint imm = (o >> s) & 0xFFFu;
                    if ((o >> s) >= 4096u) bad = true;
                    out[k++] = (0x39400000u | (s << 30)) | (imm << 10) | (10u << 5);  // ldr{b,h,w,x} x0, [x10, #o]
                    out[k++] = (0x39000000u | (s << 30)) | (imm << 10) | (9u << 5);   // str  x0, [x9, #o]
                    o += 1u << s;
                }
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
                && op.code != OP_STORE_IDX;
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
            uint x9_reg = skip_x9_base_reg(op);
            uint ra_p = (x9_reg == 0u) ? patch_ra_reg(op, info1) : 0u;
            uint rb_p = (x9_reg == 0u) ? patch_rb_reg(op, info1) : 0u;
            bool fwd_w3 = (x9_reg == 0u) && (ra_p == 0u) && can_prev && can_forward_ovf_w3(ops[gid - 1u], op);
            uint skip_w0, skip_w1;
            if (x9_reg != 0u) {
                skip_w0 = 1u;
                skip_w1 = (prev_prod != 0u && can_forward_store_val_p(prev_prod, ops[gid - 1u], op)) ? 1u : 0u;
            } else {
                skip_w0 = ((ra_p != 0u) || fwd_w3 || (prev_prod != 0u && can_forward_p(prev_prod, info1, ops[gid - 1u], op))) ? 1u : 0u;
                skip_w1 = (rb_p != 0u) ? 1u : 0u;
            }
            uint n_skip = skip_w0 + skip_w1;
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
                out[1] = (rep_w0 != 0u) ? rep_w0 : sw[0];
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
                    if ((wi == 0u && skip_w0 != 0u) || (wi == 1u && skip_w1 != 0u)) continue;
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
                    if (wi == 1u || (wi == 0u && rep_w0 != 0u) || (wi == 2u && rep_w2 != 0u)) continue;
                    dst_i = (wi == 0u) ? 1u : wi;
                } else if (fwd_x9) {
                    if (wi == 0u || (wi == 1u && rep_w1 != 0u) || (wi == 2u && rep_w2 != 0u)) continue;
                    dst_i = wi;
                } else {
                    if ((wi == 0u && (skip_w0 != 0u || rep_w0 != 0u))
                        || (wi == 1u && (skip_w1 != 0u || rep_w1 != 0u))
                        || (wi == 2u && rep_w2 != 0u)) continue;
                    dst_i = wi - ((wi > 0u) ? skip_w0 : 0u) - ((wi > 1u) ? skip_w1 : 0u);
                }
                uint kind = (h >> 8) & 0xFFu;
                uint src = (h >> 16) & 0xFFu;
                ulong v = src_value(src, op, op_off, block_first, func_first, L, counts.xyz, bad_id);
                out[dst_i] = patch_word(out[dst_i], kind, v, pc0 + 4ul * dst_i, bad);
            }
            if (x9_reg != 0u) {
                uint rn_mask = ~0x3E0u;
                uint rn_bits = x9_reg << 5u;
                if (op.code == OP_LOAD) {
                    out[0] = (out[0] & rn_mask) | rn_bits;
                    if (op.ty == 4u) out[1] = (out[1] & rn_mask) | rn_bits;
                } else if (op.code == OP_LOAD_IDX) {
                    out[1] = (out[1] & rn_mask) | rn_bits;
                } else if (op.code == OP_STORE) {
                    if (op.ty == 4u) {
                        out[2] = (out[2] & rn_mask) | rn_bits;
                        out[3] = (out[3] & rn_mask) | rn_bits;
                    } else {
                        out[2u - n_skip] = (out[2u - n_skip] & rn_mask) | rn_bits;
                    }
                } else if (op.code == OP_STORE_IDX) {
                    out[2] = (out[2] & rn_mask) | rn_bits;
                }
            } else if (ra_p != 0u || rb_p != 0u) {
                uint op_wi = (((info1 >> 22u) & 7u) != 0u) ? 2u : 1u;
                uint op_dst = op_wi - skip_w0 - ((op_wi > 1u) ? skip_w1 : 0u);
                if (ra_p != 0u) out[op_dst] |= (ra_p << 5u);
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
