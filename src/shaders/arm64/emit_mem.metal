// --- Pass C helper: Memory, bitops, immediate ALU, extern calls, rodata & misc emission ---
__attribute__((noinline))
static uint a64_emit_mem_and_misc(
    device uint* arm64_words,
    uint         pos,
    Arm64FnMeta  fn,
    uint         op,
    uint         a,
    uint         b,
    uint         c,
    int          imm,
    uint         total_arm64_words
) {
    switch (op) {
        case OP_ALLOCA: {
            uint aligned = a64_alloca_aligned(imm);
            if (aligned == 16u || aligned == 32u) {
                arm64_words[pos++] = a64_sub_imm(31u, 31u, aligned, 0u);
                arm64_words[pos++] = a64_stp_off(31u, 31u, 31u, 0);
                if (aligned == 32u) {
                    arm64_words[pos++] = a64_stp_off(31u, 31u, 31u, 2);
                }
                uint ra = a64_dst_vr(fn, a, 9u);
                arm64_words[pos++] = a64_mov_sp(ra, 31u);
                a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            } else {
                arm64_words[pos++] = a64_mov_sp(11u, 31u);           // x11 = old sp (end of zero loop)
                pos = a64_emit_sub_sp(arm64_words, pos, aligned, 10u);
                if (a64_is_hw(fn, a)) {
                    uint ra = a64_hw_reg(fn, a);
                    arm64_words[pos++] = a64_mov_sp(ra, 31u);        // hw(a) = new sp (base ptr)
                    arm64_words[pos++] = a64_mov_reg(9u, ra);        // x9 = zeroing cursor
                } else {
                    arm64_words[pos++] = a64_mov_sp(9u, 31u);        // x9 = new sp (base ptr)
                    arm64_words[pos++] = a64_str_uoff(9u, 19u, a - a64_fn_spill_base(fn));
                }
                arm64_words[pos++] = a64_stp_post(31u, 31u, 9u, 2);  // STP xzr, xzr, [x9], #16
                arm64_words[pos++] = a64_cmp_reg(9u, 11u);           // CMP x9, x11
                arm64_words[pos++] = a64_b_cond(A64_COND_LO, -2);    // B.LO -2
            }
            break;
        }

        case OP_LOAD64:
            if (a64_is_fp_reg(fn, a)) {
                uint da = a64_fp_hw_reg(a);
                if (a64_is_scaled_uoff64(imm)) {
                    uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
                    arm64_words[pos++] = a64_ldr_d_uoff(da, rb, uint(imm) >> 3);
                } else if (a64_is_simm9(imm)) {
                    uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
                    arm64_words[pos++] = a64_ldur_d(da, rb, imm);
                } else {
                    uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
                    pos = a64_emit_add_imm32_reg(arm64_words, pos, 9u, rb, 10u, imm);
                    arm64_words[pos++] = a64_ldr_d_uoff(da, 9u, 0u);
                }
            } else if (a64_is_scaled_uoff64(imm)) {
                uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
                uint ra = a64_dst_vr(fn, a, 9u);
                arm64_words[pos++] = a64_ldr_uoff(ra, rb, uint(imm) >> 3);
                a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            } else if (a64_is_simm9(imm)) {
                uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
                uint ra = a64_dst_vr(fn, a, 9u);
                arm64_words[pos++] = a64_ldur(ra, rb, imm);
                a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            } else {
                uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
                pos = a64_emit_add_imm32_reg(arm64_words, pos, 9u, rb, 10u, imm);
                uint ra = a64_dst_vr(fn, a, 9u);
                arm64_words[pos++] = a64_ldr_uoff(ra, 9u, 0u);
                a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            }
            break;

        case OP_STORE64:
            if (a64_is_fp_reg(fn, b)) {
                uint db = a64_fp_hw_reg(b);
                if (a64_is_scaled_uoff64(imm)) {
                    uint ra = a64_emit_load_vr(arm64_words, pos, fn, a, 9u);
                    arm64_words[pos++] = a64_str_d_uoff(db, ra, uint(imm) >> 3);
                } else if (a64_is_simm9(imm)) {
                    uint ra = a64_emit_load_vr(arm64_words, pos, fn, a, 9u);
                    arm64_words[pos++] = a64_stur_d(db, ra, imm);
                } else {
                    uint ra = a64_emit_load_vr(arm64_words, pos, fn, a, 9u);
                    pos = a64_emit_add_imm32_reg(arm64_words, pos, 9u, ra, 10u, imm);
                    arm64_words[pos++] = a64_str_d_uoff(db, 9u, 0u);
                }
            } else if (a64_is_scaled_uoff64(imm)) {
                uint ra = a64_emit_load_vr(arm64_words, pos, fn, a, 9u);
                uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 10u);
                arm64_words[pos++] = a64_str_uoff(rb, ra, uint(imm) >> 3);
            } else if (a64_is_simm9(imm)) {
                uint ra = a64_emit_load_vr(arm64_words, pos, fn, a, 9u);
                uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 10u);
                arm64_words[pos++] = a64_stur(rb, ra, imm);
            } else {
                uint ra = a64_emit_load_vr(arm64_words, pos, fn, a, 9u);
                pos = a64_emit_add_imm32_reg(arm64_words, pos, 9u, ra, 10u, imm);
                uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 10u);
                arm64_words[pos++] = a64_str_uoff(rb, 9u, 0u);
            }
            break;

        case OP_LDP64: {
            uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 11u);
            int slot = imm >> 3;
            bool fp_a = a64_is_fp_reg(fn, a);
            bool fp_c = a64_is_fp_reg(fn, c);
            if (fp_a && fp_c) {
                arm64_words[pos++] = a64_ldp_d_off(a64_fp_hw_reg(a), a64_fp_hw_reg(c), rb, slot);
            } else if (!fp_a && !fp_c) {
                uint ra = a64_dst_vr(fn, a, 9u);
                uint rc = a64_dst_vr(fn, c, 10u);
                arm64_words[pos++] = a64_ldp_off(ra, rc, rb, slot);
                a64_emit_store_vr(arm64_words, pos, fn, a, ra);
                a64_emit_store_vr(arm64_words, pos, fn, c, rc);
            } else if (fp_a) {
                arm64_words[pos++] = a64_ldr_d_uoff(a64_fp_hw_reg(a), rb, uint(slot));
                uint rc = a64_dst_vr(fn, c, 10u);
                arm64_words[pos++] = a64_ldr_uoff(rc, rb, uint(slot) + 1u);
                a64_emit_store_vr(arm64_words, pos, fn, c, rc);
            } else {
                uint ra = a64_dst_vr(fn, a, 9u);
                arm64_words[pos++] = a64_ldr_uoff(ra, rb, uint(slot));
                arm64_words[pos++] = a64_ldr_d_uoff(a64_fp_hw_reg(c), rb, uint(slot) + 1u);
                a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            }
            break;
        }

        case OP_STP64: {
            uint ra = a64_emit_load_vr(arm64_words, pos, fn, a, 11u);
            int slot = imm >> 3;
            bool fp_b = a64_is_fp_reg(fn, b);
            bool fp_c = a64_is_fp_reg(fn, c);
            if (fp_b && fp_c) {
                arm64_words[pos++] = a64_stp_d_off(a64_fp_hw_reg(b), a64_fp_hw_reg(c), ra, slot);
            } else if (!fp_b && !fp_c) {
                uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
                uint rc = a64_emit_load_vr(arm64_words, pos, fn, c, 10u);
                arm64_words[pos++] = a64_stp_off(rb, rc, ra, slot);
            } else if (fp_b) {
                uint rc = a64_emit_load_vr(arm64_words, pos, fn, c, 10u);
                arm64_words[pos++] = a64_str_d_uoff(a64_fp_hw_reg(b), ra, uint(slot));
                arm64_words[pos++] = a64_str_uoff(rc, ra, uint(slot) + 1u);
            } else {
                uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
                arm64_words[pos++] = a64_str_uoff(rb, ra, uint(slot));
                arm64_words[pos++] = a64_str_d_uoff(a64_fp_hw_reg(c), ra, uint(slot) + 1u);
            }
            break;
        }

        case OP_LOAD_IDX64: {
            uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
            uint rc = a64_emit_load_vr(arm64_words, pos, fn, c, 10u);
            uint ra = a64_dst_vr(fn, a, 9u);
            arm64_words[pos++] = a64_ldr_reg_lsl3(ra, rb, rc);
            a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            break;
        }

        case OP_STORE_IDX64: {
            uint ra = a64_emit_load_vr(arm64_words, pos, fn, a, 9u);
            uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 10u);
            uint rc = (imm != 0) ? 31u : a64_emit_load_vr(arm64_words, pos, fn, c, 11u);
            arm64_words[pos++] = a64_str_reg_lsl3(rc, ra, rb);
            break;
        }

        case OP_SHL_IMM:
        case OP_SHR_IMM:
        case OP_LSHR_IMM:
        case OP_AND_MASK:
        case OP_ROR_IMM:
        case OP_CLZ:
        case OP_BSWAP: {
            uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
            uint ra = a64_dst_vr(fn, a, 9u);
            uint uimm = as_type<uint>(imm);
            uint insn = 0u;
            if (op == OP_SHL_IMM)       insn = a64_lsl_imm(ra, rb, uimm & 63u);
            else if (op == OP_SHR_IMM)  insn = a64_asr_imm(ra, rb, uimm & 63u);
            else if (op == OP_LSHR_IMM) insn = a64_lsr_imm(ra, rb, uimm & 63u);
            else if (op == OP_AND_MASK) {
                uint k = (uimm < 1u) ? 1u : ((uimm > 63u) ? 63u : uimm);
                insn = (k == 32u) ? a64_mov_w(ra, rb) : a64_and_mask_imm(ra, rb, k);
            } else if (op == OP_CLZ) {
                insn = (c != 0u) ? a64_clz_w(ra, rb) : a64_clz_x(ra, rb);
            } else if (op == OP_BSWAP) {
                insn = (c != 0u) ? a64_rev_w(ra, rb) : a64_rev_x(ra, rb);
            } else {
                insn = (c != 0u) ? a64_ror32_imm(ra, rb, uimm & 31u) : a64_ror64_imm(ra, rb, uimm & 63u);
            }
            arm64_words[pos++] = insn;
            a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            break;
        }

        case OP_CTZ: {
            uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
            uint ra = a64_dst_vr(fn, a, 9u);
            arm64_words[pos++] = (c != 0u) ? a64_rbit_w(ra, rb) : a64_rbit_x(ra, rb);
            arm64_words[pos++] = (c != 0u) ? a64_clz_w(ra, ra) : a64_clz_x(ra, ra);
            a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            break;
        }

        case OP_POPCNT: {
            uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
            uint ra = a64_dst_vr(fn, a, 9u);
            if (c != 0u) {
                arm64_words[pos++] = a64_mov_w(9u, rb);
                arm64_words[pos++] = a64_fmov_d_x(0u, 9u);
            } else {
                arm64_words[pos++] = a64_fmov_d_x(0u, rb);
            }
            arm64_words[pos++] = a64_cnt_8b(0u, 0u);
            arm64_words[pos++] = a64_addv_8b(0u, 0u);
            arm64_words[pos++] = a64_umov_b0(ra, 0u);
            a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            break;
        }

        case OP_LOAD_IDX8: {
            uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
            uint rc = a64_emit_load_vr(arm64_words, pos, fn, c, 10u);
            uint ra = a64_dst_vr(fn, a, 9u);
            arm64_words[pos++] = a64_ldrb_reg(ra, rb, rc);
            a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            break;
        }

        case OP_STORE_IDX8: {
            uint ra = a64_emit_load_vr(arm64_words, pos, fn, a, 9u);
            uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 10u);
            uint rc = (imm != 0) ? 31u : a64_emit_load_vr(arm64_words, pos, fn, c, 11u);
            arm64_words[pos++] = a64_strb_reg(rc, ra, rb);
            break;
        }

        case OP_ADD_IMM:
            if (!(a == b && imm == 0)) {
                uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
                uint ra = a64_dst_vr(fn, a, 9u);
                pos = a64_emit_add_imm32_reg(arm64_words, pos, ra, rb, 10u, imm);
                a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            }
            break;

        case OP_EXTERN_CALL:
            if (imm < 0 || uint(imm) >= A64_RT_NUM_BUILTINS) {
                arm64_words[pos++] = a64_brk(0xFFFEu);
            } else {
                uint reg_args = (c < 8u) ? c : 8u;
                uint sb = a64_fn_spill_base(fn);
                for (uint i = 0u; i < reg_args; i++) {
                    uint vr = b + i;
                    if (a64_is_hw(fn, vr)) {
                        uint src = a64_hw_reg(fn, vr);
                        if (src != i) {
                            arm64_words[pos++] = a64_mov_reg(i, src);
                        }
                    } else {
                        arm64_words[pos++] = a64_ldr_uoff(i, 19u, vr - sb);
                    }
                }
                uint stub_word = a64_rt_table_word(total_arm64_words) + uint(imm) * A64_RT_STUB_WORDS;
                int rel = int(stub_word) - int(pos);
                arm64_words[pos++] = a64_bl(rel);
                if (a64_is_hw(fn, a)) {
                    uint dst = a64_hw_reg(fn, a);
                    if (dst != 0u) {
                        arm64_words[pos++] = a64_mov_reg(dst, 0u);
                    }
                } else {
                    arm64_words[pos++] = a64_str_uoff(0u, 19u, a - sb);
                }
            }
            break;

        case OP_LOAD8:
            if (a64_is_uoff8(imm)) {
                uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
                uint ra = a64_dst_vr(fn, a, 9u);
                arm64_words[pos++] = a64_ldrb_uoff(ra, rb, uint(imm));
                a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            } else if (a64_is_simm9(imm)) {
                uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
                uint ra = a64_dst_vr(fn, a, 9u);
                arm64_words[pos++] = a64_ldurb(ra, rb, imm);
                a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            } else {
                uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
                pos = a64_emit_add_imm32_reg(arm64_words, pos, 9u, rb, 10u, imm);
                uint ra = a64_dst_vr(fn, a, 9u);
                arm64_words[pos++] = a64_ldrb_uoff(ra, 9u, 0u);
                a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            }
            break;

        case OP_STORE8:
            if (a64_is_uoff8(imm)) {
                uint ra = a64_emit_load_vr(arm64_words, pos, fn, a, 9u);
                uint rb = (c != 0u) ? 31u : a64_emit_load_vr(arm64_words, pos, fn, b, 10u);
                arm64_words[pos++] = a64_strb_uoff(rb, ra, uint(imm));
            } else if (a64_is_simm9(imm)) {
                uint ra = a64_emit_load_vr(arm64_words, pos, fn, a, 9u);
                uint rb = (c != 0u) ? 31u : a64_emit_load_vr(arm64_words, pos, fn, b, 10u);
                arm64_words[pos++] = a64_sturb(rb, ra, imm);
            } else {
                uint ra = a64_emit_load_vr(arm64_words, pos, fn, a, 9u);
                pos = a64_emit_add_imm32_reg(arm64_words, pos, 9u, ra, 10u, imm);
                uint rb = (c != 0u) ? 31u : a64_emit_load_vr(arm64_words, pos, fn, b, 10u);
                arm64_words[pos++] = a64_strb_uoff(rb, 9u, 0u);
            }
            break;

        case OP_RODATA_ADDR: {
            uint rodata_w = a64_rodata_word(total_arm64_words);
            uint delta_u = ((rodata_w - pos) * 4u) + as_type<uint>(imm);
            uint ra = a64_dst_vr(fn, a, 9u);
            arm64_words[pos++] = a64_adr(9u, 0);
            arm64_words[pos++] = a64_movz(10u, delta_u & 0xFFFFu, 0u);
            arm64_words[pos++] = a64_movk(10u, delta_u >> 16, 1u);
            arm64_words[pos++] = a64_add_sxtw(ra, 9u, 10u);
            a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            break;
        }

        case OP_XOR_SHIFT: {
            uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
            uint rc = a64_emit_load_vr(arm64_words, pos, fn, c, 10u);
            uint ra = a64_dst_vr(fn, a, 9u);
            uint u = as_type<uint>(imm);
            uint st = (u >> 6) & 3u;
            bool is32 = ((u >> 8) & 1u) != 0u;
            arm64_words[pos++] = a64_eor_shift_reg(ra, rb, rc, st, u & 63u, is32);
            a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            break;
        }

        case OP_CINC: {
            uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
            uint rc = a64_emit_load_vr(arm64_words, pos, fn, c, 10u);
            uint ra = a64_dst_vr(fn, a, 9u);
            arm64_words[pos++] = a64_cmp_imm(rc, 0u);
            arm64_words[pos++] = a64_csinc(ra, rb, rb, (imm != 0) ? A64_COND_NE : A64_COND_EQ);
            a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            break;
        }

        case OP_TRAP:
            arm64_words[pos++] = a64_brk(as_type<uint>(imm) & 0xFFFFu);
            break;

        default:
            arm64_words[pos++] = a64_brk(0xFFFFu);
            break;
    }
    return pos;
}
