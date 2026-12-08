// --- Pass C: Emit exact AArch64 machine words & resolve all branches/calls in parallel ---
kernel void arm64_emit_code(
    device const ulong*       mir_code          [[buffer(0)]],
    device const Arm64FnMeta* fn_metas          [[buffer(1)]],
    device const uint*        arm64_offsets     [[buffer(2)]],
    device uint*              arm64_words       [[buffer(3)]],
    constant uint&            num_fns           [[buffer(4)]],
    constant uint&            total_insns       [[buffer(5)]],
    constant uint&            total_arm64_words [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total_insns) return;

    uint pos = arm64_offsets[gid];
    Arm64FnMeta fn = Arm64FnMeta{0u, 0xFFFFFFFFu, 0u, 256u};
    uint fid = a64_find_fn(fn_metas, num_fns, gid);
    uint fn_pc = 0xFFFFFFFFu;
    uint fn_prolog_len = 0u;
    bool shrink = false;

    if (fid != 0xFFFFFFFFu) {
        fn = fn_metas[fid];
        shrink = (fn.max_regs & A64_FN_SHRINK_WRAP) != 0u;
        fn_pc = shrink ? ((gid == fn.pc) ? 0xFFFFFFFFu : (fn.pc + 2u)) : fn.pc;
        fn_prolog_len = a64_count_prologue(fn);
        uint prolog_gid = shrink ? (fn.pc + 2u) : fn.pc;
        if (gid == prolog_gid) {
            pos = a64_emit_prologue(arm64_words, pos, fn);
        }
        if (shrink && gid < fn.pc + 2u) {
            fn.max_regs |= A64_FN_LEAF_FAST;
        }
    }

    ulong word = mir_code[gid];
    uint op = uint(word & 0xFFUL);
    uint a  = uint((word >> 8) & 0xFFUL);
    uint b  = uint((word >> 16) & 0xFFUL);
    uint c  = uint((word >> 24) & 0xFFUL);
    int imm = as_type<int>(uint(word >> 32));
    bool short_br = (fn.code_len <= A64_SHORT_FN_MAX);
    uint fn_end = (fn.code_len == 0xFFFFFFFFu) ? total_insns : (fn.pc + fn.code_len);

    switch (op) {
        case OP_NOP:
            arm64_words[pos++] = a64_nop();
            break;

        case OP_LOAD_IMM: {
            bool next_hi = (gid + 1u < fn_end) && (!shrink || gid + 1u != fn.pc + 2u) &&
                (uint(mir_code[gid + 1u] & 0xFFUL) == OP_LOAD_HI32) &&
                (uint((mir_code[gid + 1u] >> 8) & 0xFFUL) == a);
            if (next_hi) {
                uint hi = uint(mir_code[gid + 1u] >> 32);
                ulong bits = ulong(as_type<uint>(imm)) | (ulong(hi) << 32);
                if (a64_is_fp_reg(fn, a)) {
                    uint da = a64_fp_hw_reg(a);
                    uint imm8 = a64_encode_f64_imm8(bits);
                    if (bits == 0UL) {
                        arm64_words[pos++] = a64_fmov_d_x(da, 31u);
                    } else if (imm8 != 0xFFFFFFFFu) {
                        arm64_words[pos++] = a64_fmov_d_imm(da, imm8);
                    } else {
                        pos = a64_emit_load_u64(arm64_words, pos, 9u, bits);
                        arm64_words[pos++] = a64_fmov_d_x(da, 9u);
                    }
                } else {
                    uint ra = a64_dst_vr(fn, a, 9u);
                    pos = a64_emit_load_u64(arm64_words, pos, ra, bits);
                    a64_emit_store_vr(arm64_words, pos, fn, a, ra);
                }
            } else if (a64_is_fp_reg(fn, a)) {
                uint da = a64_fp_hw_reg(a);
                if (imm == 0) {
                    arm64_words[pos++] = a64_fmov_d_x(da, 31u);
                } else {
                    pos = a64_emit_load_imm32(arm64_words, pos, 9u, imm);
                    arm64_words[pos++] = a64_fmov_d_x(da, 9u);
                }
            } else {
                uint ra = a64_dst_vr(fn, a, 9u);
                pos = a64_emit_load_imm32(arm64_words, pos, ra, imm);
                a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            }
            break;
        }

        case OP_LOAD_HI32: {
            bool prev_imm = (gid > fn.pc) && (!shrink || gid != fn.pc + 2u) &&
                (uint(mir_code[gid - 1u] & 0xFFUL) == OP_LOAD_IMM) &&
                (uint((mir_code[gid - 1u] >> 8) & 0xFFUL) == a);
            if (!prev_imm) {
                uint hi = as_type<uint>(imm);
                uint ra = a64_emit_load_vr(arm64_words, pos, fn, a, 9u);
                if (hi == 0u) {
                    arm64_words[pos++] = a64_mov_w(ra, ra);
                } else {
                    arm64_words[pos++] = a64_movk(ra, hi & 0xFFFFu, 2u);
                    arm64_words[pos++] = a64_movk(ra, hi >> 16, 3u);
                }
                a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            }
            break;
        }

        case OP_MOV:
            if (a == b) {
                // no-op
            } else if (a64_is_fp_reg(fn, a) && a64_is_fp_reg(fn, b)) {
                arm64_words[pos++] = a64_fmov_d_d(a64_fp_hw_reg(a), a64_fp_hw_reg(b));
            } else if (a64_is_fp_reg(fn, a)) {
                uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
                arm64_words[pos++] = a64_fmov_d_x(a64_fp_hw_reg(a), rb);
            } else if (a64_is_fp_reg(fn, b)) {
                uint ra = a64_dst_vr(fn, a, 9u);
                arm64_words[pos++] = a64_fmov_x_d(ra, a64_fp_hw_reg(b));
                a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            } else if (a64_is_hw(fn, a) && a64_is_hw(fn, b)) {
                arm64_words[pos++] = a64_mov_reg(a64_hw_reg(fn, a), a64_hw_reg(fn, b));
            } else if (a64_is_hw(fn, a)) {
                arm64_words[pos++] = a64_ldr_uoff(a64_hw_reg(fn, a), 19u, b - a64_fn_spill_base(fn));
            } else if (a64_is_hw(fn, b)) {
                arm64_words[pos++] = a64_str_uoff(a64_hw_reg(fn, b), 19u, a - a64_fn_spill_base(fn));
            } else {
                uint sb = a64_fn_spill_base(fn);
                arm64_words[pos++] = a64_ldr_uoff(9u, 19u, b - sb);
                arm64_words[pos++] = a64_str_uoff(9u, 19u, a - sb);
            }
            break;

        case OP_ADD:
        case OP_SUB:
        case OP_MUL:
        case OP_DIV:
        case OP_UDIV:
        case OP_BIT_AND:
        case OP_BIT_OR:
        case OP_BIT_XOR:
        case OP_SHL:
        case OP_SHR:
        case OP_LSHR:
        case OP_BIT_BIC:
        case OP_ADD_SHL: {
            uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
            uint rc = a64_emit_load_vr(arm64_words, pos, fn, c, 10u);
            uint ra = a64_dst_vr(fn, a, 9u);
            uint insn = 0u;
            if (op == OP_ADD)          insn = a64_add_reg(ra, rb, rc);
            else if (op == OP_SUB)     insn = a64_sub_reg(ra, rb, rc);
            else if (op == OP_MUL)     insn = a64_mul(ra, rb, rc);
            else if (op == OP_DIV)     insn = a64_sdiv(ra, rb, rc);
            else if (op == OP_UDIV)    insn = a64_udiv(ra, rb, rc);
            else if (op == OP_BIT_AND) insn = a64_and_reg(ra, rb, rc);
            else if (op == OP_BIT_OR)  insn = a64_orr_reg(ra, rb, rc);
            else if (op == OP_BIT_XOR) insn = a64_eor_reg(ra, rb, rc);
            else if (op == OP_BIT_BIC) insn = a64_bic_reg(ra, rb, rc);
            else if (op == OP_ADD_SHL) {
                uint sh = as_type<uint>(imm) & 63u;
                insn = ((as_type<uint>(imm) & 0x100u) != 0u) ? a64_sub_reg_lsl(ra, rb, rc, sh) : a64_add_reg_lsl(ra, rb, rc, sh);
            }
            else if (op == OP_SHL)     insn = a64_lslv(ra, rb, rc);
            else if (op == OP_SHR)     insn = a64_asrv(ra, rb, rc);
            else                       insn = a64_lsrv(ra, rb, rc);
            if (imm == 1 && (op == OP_ADD || op == OP_SUB || op == OP_MUL ||
                             op == OP_BIT_AND || op == OP_BIT_OR || op == OP_BIT_XOR || op == OP_BIT_BIC)) {
                insn &= 0x7FFFFFFFu;
            }
            arm64_words[pos++] = insn;
            a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            break;
        }

        case OP_MADD:
        case OP_MSUB: {
            uint d = as_type<uint>(imm) & 0xFFu;
            uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
            uint rc = a64_emit_load_vr(arm64_words, pos, fn, c, 10u);
            uint rd = a64_emit_load_vr(arm64_words, pos, fn, d, 11u);
            uint ra = a64_dst_vr(fn, a, 9u);
            arm64_words[pos++] = (op == OP_MADD) ? a64_madd(ra, rb, rc, rd) : a64_msub(ra, rb, rc, rd);
            a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            break;
        }

        case OP_SELECT: {
            uint d = as_type<uint>(imm) & 0xFFu;
            if (a64_is_fp_reg(fn, a) || a64_is_fp_reg(fn, b) || a64_is_fp_reg(fn, c)) {
                uint db = a64_emit_load_fp(arm64_words, pos, fn, b, 0u, 9u);
                uint dc = a64_emit_load_fp(arm64_words, pos, fn, c, 1u, 10u);
                uint rd = a64_emit_load_vr(arm64_words, pos, fn, d, 11u);
                uint da = a64_dst_fp(fn, a, 0u);
                arm64_words[pos++] = a64_cmp_imm(rd, 0u);
                arm64_words[pos++] = a64_fcsel(da, db, dc, A64_COND_NE);
                a64_emit_store_fp(arm64_words, pos, fn, a, da);
            } else {
                uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
                uint rc = a64_emit_load_vr(arm64_words, pos, fn, c, 10u);
                uint rd = a64_emit_load_vr(arm64_words, pos, fn, d, 11u);
                uint ra = a64_dst_vr(fn, a, 9u);
                arm64_words[pos++] = a64_cmp_imm(rd, 0u);
                arm64_words[pos++] = a64_csel(ra, rb, rc, A64_COND_NE);
                a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            }
            break;
        }

        case OP_CMP_SELECT: {
            uint u = as_type<uint>(imm);
            uint lhs = u & 0xFFu;
            uint rhs = (u >> 8) & 0xFFu;
            uint fl = (u >> 16) & 0xFFu;
            uint cond = 0u;
            if ((fl & CMP_FLAG_FLOAT) != 0u) {
                uint dl = a64_emit_load_fp(arm64_words, pos, fn, lhs, 0u, 9u);
                if ((fl & CMP_FLAG_IMM8) != 0u) {
                    arm64_words[pos++] = a64_fcmp_zero(dl);
                } else {
                    uint dr = a64_emit_load_fp(arm64_words, pos, fn, rhs, 1u, 10u);
                    arm64_words[pos++] = a64_fcmp(dl, dr);
                }
                cond = a64_cmp_float_jump_cond(fl | CMP_FLAG_JNZ);
            } else {
                uint rl = a64_emit_load_vr(arm64_words, pos, fn, lhs, 9u);
                if ((fl & CMP_FLAG_IMM8) != 0u) {
                    arm64_words[pos++] = ((fl & CMP_FLAG_IMM_SH12) != 0u)
                        ? a64_cmp_imm_sh12(rl, rhs)
                        : a64_cmp_imm(rl, rhs);
                } else {
                    uint rr = a64_emit_load_vr(arm64_words, pos, fn, rhs, 10u);
                    arm64_words[pos++] = a64_cmp_reg(rl, rr);
                }
                cond = a64_cmp_cond_to_a64(fl);
            }
            if (a64_is_fp_reg(fn, a) || a64_is_fp_reg(fn, b) || a64_is_fp_reg(fn, c)) {
                uint db = a64_emit_load_fp(arm64_words, pos, fn, b, 0u, 9u);
                uint dc = a64_emit_load_fp(arm64_words, pos, fn, c, 1u, 10u);
                uint da = a64_dst_fp(fn, a, 0u);
                arm64_words[pos++] = a64_fcsel(da, db, dc, cond);
                a64_emit_store_fp(arm64_words, pos, fn, a, da);
            } else {
                uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
                uint rc = a64_emit_load_vr(arm64_words, pos, fn, c, 10u);
                uint ra = a64_dst_vr(fn, a, 9u);
                arm64_words[pos++] = a64_csel(ra, rb, rc, cond);
                a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            }
            break;
        }

        case OP_MOD:
        case OP_UMOD: {
            uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
            uint rc = a64_emit_load_vr(arm64_words, pos, fn, c, 10u);
            uint ra = a64_dst_vr(fn, a, 9u);
            arm64_words[pos++] = (op == OP_MOD) ? a64_sdiv(11u, rb, rc) : a64_udiv(11u, rb, rc);
            arm64_words[pos++] = a64_msub(ra, 11u, rc, rb);
            a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            break;
        }

        case OP_UDIV_IMM: {
            ulong m = 0UL;
            uint sh = 0u;
            a64_magic_div63(as_type<uint>(imm), m, sh);
            uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
            uint ra = a64_dst_vr(fn, a, 9u);
            pos = a64_emit_load_u64(arm64_words, pos, 10u, m);
            arm64_words[pos++] = a64_umulh(ra, rb, 10u);
            if (sh != 0u) {
                arm64_words[pos++] = a64_lsr_imm(ra, ra, sh);
            }
            a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            break;
        }

        case OP_UMOD_IMM: {
            uint d = as_type<uint>(imm);
            if (d < 3u) d = 3u;
            ulong m = 0UL;
            uint sh = 0u;
            a64_magic_div63(d, m, sh);
            uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
            uint ra = a64_dst_vr(fn, a, 9u);
            pos = a64_emit_load_u64(arm64_words, pos, 10u, m);
            arm64_words[pos++] = a64_umulh(11u, rb, 10u);
            if (sh != 0u) {
                arm64_words[pos++] = a64_lsr_imm(11u, 11u, sh);
            }
            pos = a64_emit_load_u32(arm64_words, pos, 10u, d);
            arm64_words[pos++] = a64_msub(ra, 11u, 10u, rb);
            a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            break;
        }

        case OP_FADD:
        case OP_FSUB:
        case OP_FMUL:
        case OP_FDIV: {
            uint db = a64_emit_load_fp(arm64_words, pos, fn, b, 0u, 9u);
            uint dc = a64_emit_load_fp(arm64_words, pos, fn, c, 1u, 10u);
            uint da = a64_dst_fp(fn, a, 0u);
            uint finsn = 0u;
            if (op == OP_FADD)      finsn = a64_fadd(da, db, dc);
            else if (op == OP_FSUB) finsn = a64_fsub(da, db, dc);
            else if (op == OP_FMUL) finsn = a64_fmul(da, db, dc);
            else                    finsn = a64_fdiv(da, db, dc);
            arm64_words[pos++] = finsn;
            a64_emit_store_fp(arm64_words, pos, fn, a, da);
            break;
        }

        case OP_FMADD: {
            uint d = as_type<uint>(imm) & 0xFFu;
            uint db = a64_emit_load_fp(arm64_words, pos, fn, b, 0u, 9u);
            uint dc = a64_emit_load_fp(arm64_words, pos, fn, c, 1u, 10u);
            uint dd = a64_emit_load_fp(arm64_words, pos, fn, d, 30u, 11u);
            uint da = a64_dst_fp(fn, a, 0u);
            arm64_words[pos++] = a64_fmadd(da, db, dc, dd);
            a64_emit_store_fp(arm64_words, pos, fn, a, da);
            break;
        }

        case OP_FNEG:
        case OP_FABS: {
            if (a64_is_fp_reg(fn, a) || a64_is_fp_reg(fn, b)) {
                uint db = a64_emit_load_fp(arm64_words, pos, fn, b, 0u, 9u);
                uint da = a64_dst_fp(fn, a, 0u);
                arm64_words[pos++] = (op == OP_FNEG) ? a64_fneg(da, db) : a64_fabs(da, db);
                a64_emit_store_fp(arm64_words, pos, fn, a, da);
            } else {
                uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
                uint ra = a64_dst_vr(fn, a, 9u);
                arm64_words[pos++] = (op == OP_FNEG) ? a64_eor_imm_signbit(ra, rb) : a64_and_imm_clear_signbit(ra, rb);
                a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            }
            break;
        }

        case OP_FSQRT:
        case OP_FFLOOR:
        case OP_FCEIL:
        case OP_FROUND:
        case OP_FTRUNC: {
            uint db = a64_emit_load_fp(arm64_words, pos, fn, b, 0u, 9u);
            uint da = a64_dst_fp(fn, a, 0u);
            uint finsn = a64_fsqrt(da, db);
            if (op == OP_FFLOOR)      finsn = a64_frintm(da, db);
            else if (op == OP_FCEIL)  finsn = a64_frintp(da, db);
            else if (op == OP_FROUND) finsn = a64_frinta(da, db);
            else if (op == OP_FTRUNC) finsn = a64_frintz(da, db);
            arm64_words[pos++] = finsn;
            a64_emit_store_fp(arm64_words, pos, fn, a, da);
            break;
        }

        case OP_I64_TO_F64:
        case OP_U64_TO_F64: {
            uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
            uint da = a64_dst_fp(fn, a, 0u);
            arm64_words[pos++] = (op == OP_I64_TO_F64) ? a64_scvtf(da, rb) : a64_ucvtf(da, rb);
            a64_emit_store_fp(arm64_words, pos, fn, a, da);
            break;
        }

        case OP_F64_TO_I64:
        case OP_F64_TO_U64: {
            uint db = a64_emit_load_fp(arm64_words, pos, fn, b, 0u, 9u);
            uint ra = a64_dst_vr(fn, a, 9u);
            arm64_words[pos++] = (op == OP_F64_TO_I64) ? a64_fcvtzs(ra, db) : a64_fcvtzu(ra, db);
            a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            break;
        }

        case OP_FEQ:
        case OP_FNE:
        case OP_FLT:
        case OP_FLE:
        case OP_FGT:
        case OP_FGE: {
            uint cond = A64_COND_EQ;
            if (op == OP_FNE)      cond = A64_COND_NE;
            else if (op == OP_FLT) cond = A64_COND_MI; // N==1 (false for NaN!)
            else if (op == OP_FLE) cond = A64_COND_LS; // C==0||Z==1 (false for NaN!)
            else if (op == OP_FGT) cond = A64_COND_GT; // Z==0&&N==V (false for NaN!)
            else if (op == OP_FGE) cond = A64_COND_GE; // N==V (false for NaN!)
            uint db = a64_emit_load_fp(arm64_words, pos, fn, b, 0u, 9u);
            uint dc = a64_emit_load_fp(arm64_words, pos, fn, c, 1u, 10u);
            uint ra = a64_dst_vr(fn, a, 9u);
            arm64_words[pos++] = a64_fcmp(db, dc);
            arm64_words[pos++] = a64_cset(ra, cond);
            a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            break;
        }

        case OP_NEG: {
            uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
            uint ra = a64_dst_vr(fn, a, 9u);
            arm64_words[pos++] = a64_neg_reg(ra, rb);
            a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            break;
        }

        case OP_BIT_NOT: {
            uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
            uint ra = a64_dst_vr(fn, a, 9u);
            arm64_words[pos++] = a64_mvn_reg(ra, rb);
            a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            break;
        }

        case OP_NOT:
        case OP_BOOL_NORM: {
            uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
            uint ra = a64_dst_vr(fn, a, 9u);
            arm64_words[pos++] = a64_cmp_imm(rb, 0u);
            arm64_words[pos++] = a64_cset(ra, (op == OP_NOT) ? A64_COND_EQ : A64_COND_NE);
            a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            break;
        }

        case OP_EQ:
        case OP_NE:
        case OP_LT:
        case OP_LE:
        case OP_GT:
        case OP_GE:
        case OP_ULT:
        case OP_ULE:
        case OP_UGT:
        case OP_UGE: {
            uint cond = A64_COND_EQ;
            if (op == OP_NE)       cond = A64_COND_NE;
            else if (op == OP_LT)  cond = A64_COND_LT;
            else if (op == OP_LE)  cond = A64_COND_LE;
            else if (op == OP_GT)  cond = A64_COND_GT;
            else if (op == OP_GE)  cond = A64_COND_GE;
            else if (op == OP_ULT) cond = A64_COND_LO;
            else if (op == OP_ULE) cond = A64_COND_LS;
            else if (op == OP_UGT) cond = A64_COND_HI;
            else if (op == OP_UGE) cond = A64_COND_HS;
            uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 9u);
            uint rc = a64_emit_load_vr(arm64_words, pos, fn, c, 10u);
            uint ra = a64_dst_vr(fn, a, 9u);
            arm64_words[pos++] = a64_cmp_reg(rb, rc);
            arm64_words[pos++] = a64_cset(ra, cond);
            a64_emit_store_vr(arm64_words, pos, fn, a, ra);
            break;
        }

        case OP_JMP: {
            int target_mir_s = int(gid) + imm;
            uint target_word = pos;
            if (target_mir_s >= 0 && uint(target_mir_s) < total_insns) {
                uint target_mir = uint(target_mir_s);
                target_word = arm64_offsets[target_mir];
                if (target_mir == fn_pc) {
                    target_word += fn_prolog_len;
                }
            }
            int rel = int(target_word) - int(pos);
            arm64_words[pos++] = a64_b(rel);
            break;
        }

        case OP_JZ:
        case OP_JNZ: {
            uint ra = a64_emit_load_vr(arm64_words, pos, fn, a, 9u);
            int target_mir_s = int(gid) + imm;
            uint target_word = pos;
            if (target_mir_s >= 0 && uint(target_mir_s) < total_insns) {
                uint target_mir = uint(target_mir_s);
                target_word = arm64_offsets[target_mir];
                if (target_mir == fn_pc) {
                    target_word += fn_prolog_len;
                }
            }
            if (short_br) {
                int rel = int(target_word) - int(pos);
                arm64_words[pos++] = (op == OP_JZ) ? a64_cbz(ra, rel) : a64_cbnz(ra, rel);
            } else {
                arm64_words[pos++] = (op == OP_JZ) ? a64_cbnz(ra, 2) : a64_cbz(ra, 2);
                int rel = int(target_word) - int(pos);
                arm64_words[pos++] = a64_b(rel);
            }
            break;
        }

        case OP_TBZ: {
            uint ra = a64_emit_load_vr(arm64_words, pos, fn, a, 9u);
            uint bit = b & 63u;
            bool short_tbz = (fn.max_regs & A64_FN_SHORT_TBZ) != 0u;
            int target_mir_s = int(gid) + imm;
            uint target_word = pos;
            if (target_mir_s >= 0 && uint(target_mir_s) < total_insns) {
                uint target_mir = uint(target_mir_s);
                target_word = arm64_offsets[target_mir];
                if (target_mir == fn_pc) {
                    target_word += fn_prolog_len;
                }
            }
            if (short_tbz) {
                int rel = int(target_word) - int(pos);
                arm64_words[pos++] = (c != 0u) ? a64_tbnz(ra, bit, rel) : a64_tbz(ra, bit, rel);
            } else {
                arm64_words[pos++] = (c != 0u) ? a64_tbz(ra, bit, 2) : a64_tbnz(ra, bit, 2);
                int rel = int(target_word) - int(pos);
                arm64_words[pos++] = a64_b(rel);
            }
            break;
        }

        case OP_CMP_JZ: {
            int target_mir_s = int(gid) + imm;
            uint target_word = pos;
            if (target_mir_s >= 0 && uint(target_mir_s) < total_insns) {
                uint target_mir = uint(target_mir_s);
                target_word = arm64_offsets[target_mir];
                if (target_mir == fn_pc) {
                    target_word += fn_prolog_len;
                }
            }
            if ((c & CMP_FLAG_FLOAT) != 0u) {
                uint da = a64_emit_load_fp(arm64_words, pos, fn, a, 0u, 9u);
                if ((c & CMP_FLAG_IMM8) != 0u) {
                    arm64_words[pos++] = a64_fcmp_zero(da);
                } else {
                    uint db = a64_emit_load_fp(arm64_words, pos, fn, b, 1u, 10u);
                    arm64_words[pos++] = a64_fcmp(da, db);
                }
                uint jcond = a64_cmp_float_jump_cond(c);
                if (short_br) {
                    int rel = int(target_word) - int(pos);
                    arm64_words[pos++] = a64_b_cond(jcond, rel);
                } else {
                    arm64_words[pos++] = a64_b_cond(jcond ^ 1u, 2);
                    int rel = int(target_word) - int(pos);
                    arm64_words[pos++] = a64_b(rel);
                }
            } else {
                uint ra = a64_emit_load_vr(arm64_words, pos, fn, a, 9u);
                if (a64_is_cmp_jz_cbz(c, b, short_br)) {
                    int rel = int(target_word) - int(pos);
                    bool jump_if_zero = (((c & 7u) == CMP_COND_NE) != ((c & CMP_FLAG_JNZ) != 0u));
                    arm64_words[pos++] = jump_if_zero ? a64_cbz(ra, rel) : a64_cbnz(ra, rel);
                } else {
                    if ((c & CMP_FLAG_IMM8) != 0u) {
                        arm64_words[pos++] = ((c & CMP_FLAG_IMM_SH12) != 0u)
                            ? a64_cmp_imm_sh12(ra, b)
                            : a64_cmp_imm(ra, b);
                    } else {
                        uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 10u);
                        arm64_words[pos++] = a64_cmp_reg(ra, rb);
                    }
                    uint true_cond = a64_cmp_cond_to_a64(c);
                    uint jcond = ((c & CMP_FLAG_JNZ) != 0u) ? true_cond : (true_cond ^ 1u);
                    if (short_br) {
                        int rel = int(target_word) - int(pos);
                        arm64_words[pos++] = a64_b_cond(jcond, rel);
                    } else {
                        arm64_words[pos++] = a64_b_cond(jcond ^ 1u, 2);
                        int rel = int(target_word) - int(pos);
                        arm64_words[pos++] = a64_b(rel);
                    }
                }
            }
            break;
        }

        case OP_BOUNDS_CHK: {
            uint ra = a64_emit_load_vr(arm64_words, pos, fn, a, 9u);
            if (c != 0u) {
                if (imm >= 0 && imm < 4096) {
                    arm64_words[pos++] = a64_cmp_imm(ra, uint(imm));
                } else {
                    pos = a64_emit_load_imm32(arm64_words, pos, 10u, imm);
                    arm64_words[pos++] = a64_cmp_reg(ra, 10u);
                }
            } else {
                uint rb = a64_emit_load_vr(arm64_words, pos, fn, b, 10u);
                arm64_words[pos++] = a64_cmp_reg(ra, rb);
            }
            arm64_words[pos++] = a64_b_cond(A64_COND_LO, 2); // unsigned < -> OK, skip BRK
            arm64_words[pos++] = a64_brk(uint(TRAP_BOUNDS));
            break;
        }

        case OP_CALL: {
            uint reg_args = (c < 8u) ? c : 8u;
            uint stack_args = (c > 8u) ? (c - 8u) : 0u;
            uint stack_bytes = (stack_args > 0u) ? ((stack_args * 8u + 15u) & ~15u) : 0u;
            uint sb = a64_fn_spill_base(fn);
            if (stack_args > 0u) {
                pos = a64_emit_sub_sp(arm64_words, pos, stack_bytes, 9u);
                for (uint j = 0u; j < stack_args; j++) {
                    uint vr = b + 8u + j;
                    if (a64_is_hw(fn, vr)) {
                        arm64_words[pos++] = a64_str_uoff(a64_hw_reg(fn, vr), 31u, j);
                    } else {
                        arm64_words[pos++] = a64_ldr_uoff(9u, 19u, vr - sb);
                        arm64_words[pos++] = a64_str_uoff(9u, 31u, j);
                    }
                }
            }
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
            uint target_mir = as_type<uint>(imm);
            uint target_word = (target_mir < total_insns) ? arm64_offsets[target_mir] : pos;
            // Opt v13-B: Direct-to-prologue `BL` when caller just executed the exact inverted early-exit
            // guard right before a self-recursive call into a shrink-wrapped function (`fib`, `quicksort`).
            if (shrink && target_mir == fn.pc && fn.code_len <= 64u && gid > fn.pc + 2u && c == a64_fn_param_count(fn)) {
                ulong ew = mir_code[fn.pc];
                ulong pw = mir_code[gid - 1u];
                uint eop = uint(ew & 0xFFUL), ea = uint((ew >> 8) & 0xFFUL), eb = uint((ew >> 16) & 0xFFUL), ec = uint((ew >> 24) & 0xFFUL);
                int eimm = as_type<int>(uint(ew >> 32));
                uint pop = uint(pw & 0xFFUL), pa = uint((pw >> 8) & 0xFFUL), pb = uint((pw >> 16) & 0xFFUL), pc_fl = uint((pw >> 24) & 0xFFUL);
                int pimm = as_type<int>(uint(pw >> 32));
                uint exp_b = ((ec & CMP_FLAG_IMM8) != 0u) ? eb : ((b + eb) & 0xFFu);
                if (eop == OP_CMP_JZ && eimm == 2 && pop == OP_CMP_JZ && pimm == 2
                    && pa == ((b + ea) & 0xFFu) && pb == exp_b && pc_fl == (ec ^ CMP_FLAG_JNZ)) {
                    bool targeted = false;
                    for (uint q = fn.pc; q < fn_end; q++) {
                        ulong qw = mir_code[q];
                        uint qop = uint(qw & 0xFFUL);
                        if (qop == OP_JMP || qop == OP_JZ || qop == OP_JNZ || qop == OP_CMP_JZ || qop == OP_TBZ) {
                            int qimm = as_type<int>(uint(qw >> 32));
                            if (int(q) + qimm == int(gid)) {
                                targeted = true;
                                break;
                            }
                        }
                    }
                    if (!targeted) {
                        target_word = arm64_offsets[fn.pc + 2u];
                    }
                }
            }
            int rel = int(target_word) - int(pos);
            arm64_words[pos++] = a64_bl(rel);
            if (stack_args > 0u) {
                pos = a64_emit_add_sp(arm64_words, pos, stack_bytes, 9u);
            }
            if (a64_is_hw(fn, a)) {
                uint dst = a64_hw_reg(fn, a);
                if (dst != 0u) {
                    arm64_words[pos++] = a64_mov_reg(dst, 0u);
                }
            } else {
                arm64_words[pos++] = a64_str_uoff(0u, 19u, a - sb);
            }
            break;
        }

        case OP_RET:
        case OP_RET_VOID:
            pos = a64_emit_epilogue(arm64_words, pos, fn, op, a);
            break;

        default:
            pos = a64_emit_mem_and_misc(arm64_words, pos, fn, op, a, b, c, imm, total_arm64_words);
            break;
    }
}
