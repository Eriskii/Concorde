// --- Pass A: Measure exact AArch64 word count per MIR instruction ---
kernel void arm64_measure_insns(
    device const ulong*       mir_code     [[buffer(0)]],
    device const Arm64FnMeta* fn_metas     [[buffer(1)]],
    device uint*              arm64_counts [[buffer(2)]],
    constant uint&            num_fns      [[buffer(3)]],
    constant uint&            total_insns  [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total_insns) return;

    uint count = 0u;
    Arm64FnMeta fn = Arm64FnMeta{0u, 0xFFFFFFFFu, 0u, 256u};
    bool shrink = false;
    uint fid = a64_find_fn(fn_metas, num_fns, gid);
    if (fid != 0xFFFFFFFFu) {
        fn = fn_metas[fid];
        shrink = (fn.max_regs & A64_FN_SHRINK_WRAP) != 0u;
        uint prolog_gid = shrink ? (fn.pc + 2u) : fn.pc;
        if (gid == prolog_gid) {
            count += a64_count_prologue(fn);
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
            count += 1u;
            break;
        case OP_LOAD_IMM: {
            bool next_hi = (gid + 1u < fn_end) && (!shrink || gid + 1u != fn.pc + 2u) &&
                (uint(mir_code[gid + 1u] & 0xFFUL) == OP_LOAD_HI32) &&
                (uint((mir_code[gid + 1u] >> 8) & 0xFFUL) == a);
            if (next_hi) {
                uint hi = uint(mir_code[gid + 1u] >> 32);
                ulong bits = ulong(as_type<uint>(imm)) | (ulong(hi) << 32);
                if (a64_is_fp_reg(fn, a)) {
                    count += (bits == 0UL || a64_encode_f64_imm8(bits) != 0xFFFFFFFFu)
                        ? 1u : (a64_count_load_u64(bits) + 1u);
                } else {
                    count += a64_count_load_u64(bits) + a64_count_store_vr(fn, a);
                }
            } else if (a64_is_fp_reg(fn, a)) {
                count += (imm == 0) ? 1u : (a64_count_load_imm32(imm) + 1u);
            } else {
                count += a64_count_load_imm32(imm) + a64_count_store_vr(fn, a);
            }
            break;
        }
        case OP_LOAD_HI32: {
            bool prev_imm = (gid > fn.pc) && (!shrink || gid != fn.pc + 2u) &&
                (uint(mir_code[gid - 1u] & 0xFFUL) == OP_LOAD_IMM) &&
                (uint((mir_code[gid - 1u] >> 8) & 0xFFUL) == a);
            if (!prev_imm) {
                count += a64_count_load_vr(fn, a) + ((imm == 0) ? 1u : 2u) + a64_count_store_vr(fn, a);
            }
            break;
        }
        case OP_MOV:
            if (a == b) {
                count += 0u;
            } else if (a64_is_fp_reg(fn, a) && a64_is_fp_reg(fn, b)) {
                count += 1u;
            } else if (a64_is_fp_reg(fn, a)) {
                count += a64_count_load_vr(fn, b) + 1u;
            } else if (a64_is_fp_reg(fn, b)) {
                count += 1u + a64_count_store_vr(fn, a);
            } else if (a64_is_hw(fn, a) || a64_is_hw(fn, b)) {
                count += 1u;
            } else {
                count += 2u;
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
        case OP_ADD_SHL:
        case OP_XOR_SHIFT:
            count += a64_count_load_vr(fn, b) + a64_count_load_vr(fn, c) + 1u + a64_count_store_vr(fn, a);
            break;
        case OP_CINC:
            count += a64_count_load_vr(fn, b) + a64_count_load_vr(fn, c) + 2u + a64_count_store_vr(fn, a);
            break;
        case OP_MADD:
        case OP_MSUB: {
            uint d = as_type<uint>(imm) & 0xFFu;
            count += a64_count_load_vr(fn, b) + a64_count_load_vr(fn, c) + a64_count_load_vr(fn, d) + 1u + a64_count_store_vr(fn, a);
            break;
        }
        case OP_SELECT: {
            uint d = as_type<uint>(imm) & 0xFFu;
            if (a64_is_fp_reg(fn, a) || a64_is_fp_reg(fn, b) || a64_is_fp_reg(fn, c)) {
                count += a64_count_load_fp(fn, b) + a64_count_load_fp(fn, c) + a64_count_load_vr(fn, d) + 2u + a64_count_store_fp(fn, a);
            } else {
                count += a64_count_load_vr(fn, b) + a64_count_load_vr(fn, c) + a64_count_load_vr(fn, d) + 2u + a64_count_store_vr(fn, a);
            }
            break;
        }
        case OP_CMP_SELECT: {
            uint u = as_type<uint>(imm);
            uint lhs = u & 0xFFu;
            uint rhs = (u >> 8) & 0xFFu;
            uint fl = (u >> 16) & 0xFFu;
            uint cmp_w = ((fl & CMP_FLAG_FLOAT) != 0u)
                ? (a64_count_load_fp(fn, lhs) + (((fl & CMP_FLAG_IMM8) != 0u) ? 0u : a64_count_load_fp(fn, rhs)) + 1u)
                : (((fl & CMP_FLAG_IMM8) != 0u)
                    ? (a64_count_load_vr(fn, lhs) + 1u)
                    : (a64_count_load_vr(fn, lhs) + a64_count_load_vr(fn, rhs) + 1u));
            uint sel_w = (a64_is_fp_reg(fn, a) || a64_is_fp_reg(fn, b) || a64_is_fp_reg(fn, c))
                ? (a64_count_load_fp(fn, b) + a64_count_load_fp(fn, c) + 1u + a64_count_store_fp(fn, a))
                : (a64_count_load_vr(fn, b) + a64_count_load_vr(fn, c) + 1u + a64_count_store_vr(fn, a));
            count += cmp_w + sel_w;
            break;
        }
        case OP_MOD:
        case OP_UMOD:
            count += a64_count_load_vr(fn, b) + a64_count_load_vr(fn, c) + 2u + a64_count_store_vr(fn, a);
            break;
        case OP_UDIV_IMM: {
            ulong m = 0UL;
            uint sh = 0u;
            a64_magic_div63(as_type<uint>(imm), m, sh);
            count += a64_count_load_vr(fn, b) + a64_count_load_u64(m) + 1u + ((sh != 0u) ? 1u : 0u) + a64_count_store_vr(fn, a);
            break;
        }
        case OP_UMOD_IMM: {
            uint d = as_type<uint>(imm);
            if (d < 3u) d = 3u;
            ulong m = 0UL;
            uint sh = 0u;
            a64_magic_div63(d, m, sh);
            count += a64_count_load_vr(fn, b) + a64_count_load_u64(m) + 1u + ((sh != 0u) ? 1u : 0u)
                   + a64_count_load_u32(d) + 1u + a64_count_store_vr(fn, a);
            break;
        }
        case OP_NEG:
        case OP_BIT_NOT:
        case OP_SHL_IMM:
        case OP_SHR_IMM:
        case OP_LSHR_IMM:
        case OP_AND_MASK:
        case OP_ROR_IMM:
        case OP_CLZ:
        case OP_BSWAP:
            count += a64_count_load_vr(fn, b) + 1u + a64_count_store_vr(fn, a);
            break;
        case OP_CTZ:
            count += a64_count_load_vr(fn, b) + 2u + a64_count_store_vr(fn, a);
            break;
        case OP_POPCNT:
            count += a64_count_load_vr(fn, b) + ((c != 0u) ? 5u : 4u) + a64_count_store_vr(fn, a);
            break;
        case OP_FNEG:
        case OP_FABS:
            if (a64_is_fp_reg(fn, a) || a64_is_fp_reg(fn, b)) {
                count += a64_count_load_fp(fn, b) + 1u + a64_count_store_fp(fn, a);
            } else {
                count += a64_count_load_vr(fn, b) + 1u + a64_count_store_vr(fn, a);
            }
            break;
        case OP_NOT:
        case OP_BOOL_NORM:
            count += a64_count_load_vr(fn, b) + 2u + a64_count_store_vr(fn, a);
            break;
        case OP_I64_TO_F64:
        case OP_U64_TO_F64:
            count += a64_count_load_vr(fn, b) + 1u + a64_count_store_fp(fn, a);
            break;
        case OP_F64_TO_I64:
        case OP_F64_TO_U64:
            count += a64_count_load_fp(fn, b) + 1u + a64_count_store_vr(fn, a);
            break;
        case OP_FSQRT:
        case OP_FFLOOR:
        case OP_FCEIL:
        case OP_FROUND:
        case OP_FTRUNC:
            count += a64_count_load_fp(fn, b) + 1u + a64_count_store_fp(fn, a);
            break;
        case OP_FADD:
        case OP_FSUB:
        case OP_FMUL:
        case OP_FDIV:
            count += a64_count_load_fp(fn, b) + a64_count_load_fp(fn, c) + 1u + a64_count_store_fp(fn, a);
            break;
        case OP_FMADD: {
            uint d = as_type<uint>(imm) & 0xFFu;
            count += a64_count_load_fp(fn, b) + a64_count_load_fp(fn, c) + a64_count_load_fp(fn, d) + 1u + a64_count_store_fp(fn, a);
            break;
        }
        case OP_FEQ:
        case OP_FNE:
        case OP_FLT:
        case OP_FLE:
        case OP_FGT:
        case OP_FGE:
            count += a64_count_load_fp(fn, b) + a64_count_load_fp(fn, c) + 2u + a64_count_store_vr(fn, a);
            break;
        case OP_EQ:
        case OP_NE:
        case OP_LT:
        case OP_LE:
        case OP_GT:
        case OP_GE:
        case OP_ULT:
        case OP_ULE:
        case OP_UGT:
        case OP_UGE:
            count += a64_count_load_vr(fn, b) + a64_count_load_vr(fn, c) + 2u + a64_count_store_vr(fn, a);
            break;
        case OP_JMP:
            count += 1u;
            break;
        case OP_JZ:
        case OP_JNZ:
            count += a64_count_load_vr(fn, a) + (short_br ? 1u : 2u);
            break;
        case OP_TBZ: {
            bool short_tbz = (fn.max_regs & A64_FN_SHORT_TBZ) != 0u;
            count += a64_count_load_vr(fn, a) + (short_tbz ? 1u : 2u);
            break;
        }
        case OP_CMP_JZ: {
            if ((c & CMP_FLAG_FLOAT) != 0u) {
                uint rhs_w = ((c & CMP_FLAG_IMM8) != 0u) ? 0u : a64_count_load_fp(fn, b);
                count += a64_count_load_fp(fn, a) + rhs_w + 1u + (short_br ? 1u : 2u);
            } else if (a64_is_cmp_jz_cbz(c, b, short_br)) {
                count += a64_count_load_vr(fn, a) + 1u;
            } else {
                uint cmp_w = ((c & CMP_FLAG_IMM8) != 0u) ? 1u : (a64_count_load_vr(fn, b) + 1u);
                count += a64_count_load_vr(fn, a) + cmp_w + (short_br ? 1u : 2u);
            }
            break;
        }
        case OP_BOUNDS_CHK: {
            uint cmp_w;
            if (c != 0u) {
                cmp_w = (imm >= 0 && imm < 4096) ? 1u : (a64_count_load_imm32(imm) + 1u);
            } else {
                cmp_w = a64_count_load_vr(fn, b) + 1u;
            }
            count += a64_count_load_vr(fn, a) + cmp_w + 2u;
            break;
        }
        case OP_CALL: {
            uint reg_args = (c < 8u) ? c : 8u;
            uint stack_args = (c > 8u) ? (c - 8u) : 0u;
            uint stack_bytes = (stack_args > 0u) ? ((stack_args * 8u + 15u) & ~15u) : 0u;
            uint sp_adj = (stack_args > 0u) ? a64_count_adjust_sp(stack_bytes) : 0u;
            uint stack_w = 0u;
            for (uint j = 0u; j < stack_args; j++) {
                stack_w += a64_is_hw(fn, b + 8u + j) ? 1u : 2u;
            }
            uint arg_w = 0u;
            for (uint i = 0u; i < reg_args; i++) {
                uint vr = b + i;
                if (!(a64_is_hw(fn, vr) && a64_hw_reg(fn, vr) == i)) {
                    arg_w++;
                }
            }
            uint ret_w = (a64_is_hw(fn, a) && a64_hw_reg(fn, a) == 0u) ? 0u : 1u;
            count += sp_adj * 2u + stack_w + arg_w + 1u + ret_w;
            break;
        }
        case OP_RET:
        case OP_RET_VOID:
            count += a64_count_epilogue(fn, op, a);
            break;
        case OP_ALLOCA: {
            uint aligned = a64_alloca_aligned(imm);
            if (aligned == 16u) {
                count += 3u + a64_count_store_vr(fn, a);
            } else if (aligned == 32u) {
                count += 4u + a64_count_store_vr(fn, a);
            } else {
                count += 6u + a64_count_adjust_sp(aligned);
            }
            break;
        }
        case OP_LOAD64: {
            uint dst_w = a64_is_fp_reg(fn, a) ? 0u : a64_count_store_vr(fn, a);
            if (a64_is_scaled_uoff64(imm) || a64_is_simm9(imm)) {
                count += a64_count_load_vr(fn, b) + 1u + dst_w;
            } else {
                uint rb = a64_is_hw(fn, b) ? a64_hw_reg(fn, b) : 9u;
                count += a64_count_load_vr(fn, b) + a64_count_add_imm32_reg(9u, rb, imm) + 1u + dst_w;
            }
            break;
        }
        case OP_STORE64: {
            uint val_w = a64_is_fp_reg(fn, b) ? 0u : a64_count_load_vr(fn, b);
            if (a64_is_scaled_uoff64(imm) || a64_is_simm9(imm)) {
                count += a64_count_load_vr(fn, a) + val_w + 1u;
            } else {
                uint ra = a64_is_hw(fn, a) ? a64_hw_reg(fn, a) : 9u;
                count += a64_count_load_vr(fn, a) + a64_count_add_imm32_reg(9u, ra, imm) + val_w + 1u;
            }
            break;
        }
        case OP_LDP64: {
            bool fp_a = a64_is_fp_reg(fn, a), fp_c = a64_is_fp_reg(fn, c);
            if (fp_a && fp_c) {
                count += a64_count_load_vr(fn, b) + 1u;
            } else if (!fp_a && !fp_c) {
                count += a64_count_load_vr(fn, b) + 1u + a64_count_store_vr(fn, a) + a64_count_store_vr(fn, c);
            } else {
                count += a64_count_load_vr(fn, b) + 2u + (fp_a ? a64_count_store_vr(fn, c) : a64_count_store_vr(fn, a));
            }
            break;
        }
        case OP_STP64: {
            bool fp_b = a64_is_fp_reg(fn, b), fp_c = a64_is_fp_reg(fn, c);
            if (fp_b && fp_c) {
                count += a64_count_load_vr(fn, a) + 1u;
            } else if (!fp_b && !fp_c) {
                count += a64_count_load_vr(fn, a) + a64_count_load_vr(fn, b) + a64_count_load_vr(fn, c) + 1u;
            } else {
                count += a64_count_load_vr(fn, a) + 2u + (fp_b ? a64_count_load_vr(fn, c) : a64_count_load_vr(fn, b));
            }
            break;
        }
        case OP_LOAD_IDX64:
        case OP_LOAD_IDX8:
            count += a64_count_load_vr(fn, b) + a64_count_load_vr(fn, c) + 1u + a64_count_store_vr(fn, a);
            break;
        case OP_STORE_IDX64:
        case OP_STORE_IDX8:
            count += a64_count_load_vr(fn, a) + a64_count_load_vr(fn, b)
                   + ((imm != 0) ? 0u : a64_count_load_vr(fn, c)) + 1u;
            break;
        case OP_ADD_IMM:
            if (a == b && imm == 0) {
                count += 0u;
            } else {
                uint rb = a64_is_hw(fn, b) ? a64_hw_reg(fn, b) : 9u;
                uint ra = a64_dst_vr(fn, a, 9u);
                count += a64_count_load_vr(fn, b) + a64_count_add_imm32_reg(ra, rb, imm) + a64_count_store_vr(fn, a);
            }
            break;
        case OP_EXTERN_CALL:
            if (imm < 0 || uint(imm) >= A64_RT_NUM_BUILTINS) {
                count += 1u;
            } else {
                uint reg_args = (c < 8u) ? c : 8u;
                uint arg_w = 0u;
                for (uint i = 0u; i < reg_args; i++) {
                    uint vr = b + i;
                    if (!(a64_is_hw(fn, vr) && a64_hw_reg(fn, vr) == i)) {
                        arg_w++;
                    }
                }
                uint ret_w = (a64_is_hw(fn, a) && a64_hw_reg(fn, a) == 0u) ? 0u : 1u;
                count += arg_w + 1u + ret_w;
            }
            break;
        case OP_LOAD8:
            if (a64_is_uoff8(imm) || a64_is_simm9(imm)) {
                count += a64_count_load_vr(fn, b) + 1u + a64_count_store_vr(fn, a);
            } else {
                uint rb = a64_is_hw(fn, b) ? a64_hw_reg(fn, b) : 9u;
                count += a64_count_load_vr(fn, b) + a64_count_add_imm32_reg(9u, rb, imm) + 1u + a64_count_store_vr(fn, a);
            }
            break;
        case OP_STORE8: {
            uint val_w = (c != 0u) ? 0u : a64_count_load_vr(fn, b);
            if (a64_is_uoff8(imm) || a64_is_simm9(imm)) {
                count += a64_count_load_vr(fn, a) + val_w + 1u;
            } else {
                uint ra = a64_is_hw(fn, a) ? a64_hw_reg(fn, a) : 9u;
                count += a64_count_load_vr(fn, a) + a64_count_add_imm32_reg(9u, ra, imm) + val_w + 1u;
            }
            break;
        }
        case OP_RODATA_ADDR:
            count += 4u + a64_count_store_vr(fn, a);
            break;
        case OP_TRAP:
        default:
            count += 1u;
            break;
    }

    arm64_counts[gid] = count;
}

