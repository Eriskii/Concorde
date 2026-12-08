// Pass 4: Exact 64-reg liveness + interference-graph coloring & frequency-guided register compaction.

inline ulong opt_bit64(uint r) {
    return (r < 64u) ? (1ul << r) : 0ul;
}

inline ulong opt_insn_def_mask64(ulong w) {
    uint op = opt_op(w);
    if (op == OP_LDP64) return opt_bit64(opt_a(w)) | opt_bit64(opt_c(w));
    if (op == OP_LOAD_HI32) return opt_bit64(opt_a(w));
    uint d = opt_insn_def(w);
    return (d < 64u) ? (1ul << d) : 0ul;
}

inline ulong opt_insn_use_mask64(ulong w) {
    uint op = opt_op(w);
    uint a = opt_a(w);
    uint b = opt_b(w);
    uint c = opt_c(w);
    int imm = opt_imm(w);
    switch (op) {
        case OP_NOP: case OP_LOAD_IMM: case OP_JMP: case OP_RET_VOID: case OP_ALLOCA:
        case OP_RODATA_ADDR: case OP_TRAP:
            return 0ul;
        case OP_LOAD_HI32: case OP_JZ: case OP_JNZ: case OP_TBZ: case OP_RET:
            return opt_bit64(a);
        case OP_MOV: case OP_NEG: case OP_NOT: case OP_BIT_NOT: case OP_BOOL_NORM:
        case OP_LOAD64: case OP_LOAD8: case OP_LDP64: case OP_ADD_IMM:
        case OP_FNEG: case OP_FSQRT: case OP_FABS: case OP_FFLOOR: case OP_FCEIL: case OP_FROUND: case OP_FTRUNC:
        case OP_I64_TO_F64: case OP_U64_TO_F64: case OP_F64_TO_I64: case OP_F64_TO_U64:
        case OP_SHL_IMM: case OP_SHR_IMM: case OP_LSHR_IMM: case OP_AND_MASK: case OP_ROR_IMM:
        case OP_CLZ: case OP_CTZ: case OP_BSWAP: case OP_POPCNT: case OP_UDIV_IMM: case OP_UMOD_IMM:
            return opt_bit64(b);
        case OP_STORE64:
            return opt_bit64(a) | opt_bit64(b);
        case OP_STORE8:
            return opt_bit64(a) | ((c == 0u) ? opt_bit64(b) : 0ul);
        case OP_STP64:
            return opt_bit64(a) | opt_bit64(b) | opt_bit64(c);
        case OP_BOUNDS_CHK:
            return opt_bit64(a) | ((c == 0u) ? opt_bit64(b) : 0ul);
        case OP_CMP_JZ:
            return opt_bit64(a) | (((c & CMP_FLAG_IMM8) == 0u) ? opt_bit64(b) : 0ul);
        case OP_STORE_IDX64:
        case OP_STORE_IDX8:
            return opt_bit64(a) | opt_bit64(b) | ((imm == 0) ? opt_bit64(c) : 0ul);
        case OP_CALL: case OP_EXTERN_CALL: {
            ulong m = 0ul;
            for (uint ak = 0u; ak < c; ak++) {
                uint r = b + ak;
                if (r < 64u) m |= (1ul << r);
            }
            return m;
        }
        case OP_MADD: case OP_MSUB: case OP_FMADD: case OP_SELECT:
            return opt_bit64(b) | opt_bit64(c) | opt_bit64(as_type<uint>(imm) & 0xFFu);
        case OP_CMP_SELECT: {
            uint u = as_type<uint>(imm);
            uint lhs = u & 0xFFu;
            uint rhs = (u >> 8) & 0xFFu;
            uint fl = (u >> 16) & 0xFFu;
            return opt_bit64(b) | opt_bit64(c) | opt_bit64(lhs) | (((fl & CMP_FLAG_IMM8) == 0u) ? opt_bit64(rhs) : 0ul);
        }
        default:
            return opt_bit64(b) | opt_bit64(c);
    }
}

inline void opt_accum_fp_int_masks64(ulong w, thread ulong& fp_used, thread ulong& int_used) {
    uint op = opt_op(w);
    uint a = opt_a(w);
    uint b = opt_b(w);
    uint c = opt_c(w);
    int imm = opt_imm(w);
    switch (op) {
        case OP_NOP: case OP_JMP: case OP_RET_VOID: case OP_TRAP: case OP_LOAD_IMM: case OP_RET: case OP_MOV:
            break;
        case OP_LOAD_HI32: case OP_JZ: case OP_JNZ: case OP_TBZ: case OP_RODATA_ADDR: case OP_ALLOCA:
            int_used |= opt_bit64(a); break;
        case OP_LOAD64: case OP_LDP64:
            int_used |= opt_bit64(b); break;
        case OP_STORE64: case OP_STP64:
            int_used |= opt_bit64(a); break;
        case OP_FNEG: case OP_FSQRT: case OP_FABS: case OP_FFLOOR: case OP_FCEIL: case OP_FROUND: case OP_FTRUNC:
            fp_used |= opt_bit64(a) | opt_bit64(b); break;
        case OP_I64_TO_F64: case OP_U64_TO_F64:
            fp_used |= opt_bit64(a); int_used |= opt_bit64(b); break;
        case OP_F64_TO_I64: case OP_F64_TO_U64:
            int_used |= opt_bit64(a); fp_used |= opt_bit64(b); break;
        case OP_FADD: case OP_FSUB: case OP_FMUL: case OP_FDIV:
            fp_used |= opt_bit64(a) | opt_bit64(b) | opt_bit64(c); break;
        case OP_FMADD:
            fp_used |= opt_bit64(a) | opt_bit64(b) | opt_bit64(c) | opt_bit64(as_type<uint>(imm) & 0xFFu); break;
        case OP_MADD: case OP_MSUB:
            int_used |= opt_bit64(a) | opt_bit64(b) | opt_bit64(c) | opt_bit64(as_type<uint>(imm) & 0xFFu); break;
        case OP_SELECT:
            int_used |= opt_bit64(as_type<uint>(imm) & 0xFFu); break;
        case OP_CMP_SELECT: {
            uint u = as_type<uint>(imm);
            uint lhs = u & 0xFFu;
            uint rhs = (u >> 8) & 0xFFu;
            uint fl = (u >> 16) & 0xFFu;
            if ((fl & CMP_FLAG_FLOAT) != 0u) {
                fp_used |= opt_bit64(lhs);
                if ((fl & CMP_FLAG_IMM8) == 0u) fp_used |= opt_bit64(rhs);
            } else {
                int_used |= opt_bit64(lhs);
                if ((fl & CMP_FLAG_IMM8) == 0u) int_used |= opt_bit64(rhs);
            }
            break;
        }
        case OP_FEQ: case OP_FNE: case OP_FLT: case OP_FLE: case OP_FGT: case OP_FGE:
            int_used |= opt_bit64(a); fp_used |= opt_bit64(b) | opt_bit64(c); break;
        case OP_NEG: case OP_NOT: case OP_BIT_NOT: case OP_BOOL_NORM: case OP_LOAD8:
        case OP_ADD_IMM: case OP_SHL_IMM: case OP_SHR_IMM: case OP_LSHR_IMM: case OP_AND_MASK: case OP_ROR_IMM:
        case OP_CLZ: case OP_CTZ: case OP_BSWAP: case OP_POPCNT: case OP_UDIV_IMM: case OP_UMOD_IMM:
            int_used |= opt_bit64(a) | opt_bit64(b); break;
        case OP_STORE_IDX64:
        case OP_STORE_IDX8:
            int_used |= opt_bit64(a) | opt_bit64(b) | ((imm == 0) ? opt_bit64(c) : 0ul); break;
        case OP_STORE8:
        case OP_BOUNDS_CHK:
            int_used |= opt_bit64(a) | ((c == 0u) ? opt_bit64(b) : 0ul); break;
        case OP_CMP_JZ:
            if ((c & CMP_FLAG_FLOAT) != 0u) {
                fp_used |= opt_bit64(a) | (((c & CMP_FLAG_IMM8) == 0u) ? opt_bit64(b) : 0ul);
            } else {
                int_used |= opt_bit64(a) | (((c & CMP_FLAG_IMM8) == 0u) ? opt_bit64(b) : 0ul);
            }
            break;
        case OP_CALL: case OP_EXTERN_CALL:
            int_used |= opt_bit64(a);
            for (uint ak = 0u; ak < c; ak++) {
                uint r = b + ak;
                if (r < 64u) int_used |= (1ul << r);
            }
            break;
        default:
            int_used |= opt_bit64(a) | opt_bit64(b) | opt_bit64(c); break;
    }
}

inline ulong opt_live_out_at(
    device ulong* scratch_code,
    uint          base,
    uint          live,
    uint          i,
    thread const ulong* live_in
) {
    ulong w = scratch_code[base + i];
    uint op = opt_op(w);
    int imm = opt_imm(w);
    ulong out = 0ul;
    if (op == OP_JMP) {
        int t = int(i) + imm;
        if (t >= 0 && uint(t) < live) out |= live_in[uint(t)];
    } else if (op == OP_JZ || op == OP_JNZ || op == OP_CMP_JZ || op == OP_TBZ) {
        if (i + 1u < live) out |= live_in[i + 1u];
        int t = int(i) + imm;
        if (t >= 0 && uint(t) < live) out |= live_in[uint(t)];
    } else if (op != OP_RET && op != OP_RET_VOID && op != OP_TRAP && i + 1u < live) {
        out |= live_in[i + 1u];
    }
    return out;
}

__attribute__((noinline))
static uint opt_pass_regalloc(
    device ulong* scratch_code,
    uint          base,
    uint          live,
    uint          max_reg_plus1,
    OptFnMeta     fn
) {
    ushort loop_lo[16];
    ushort loop_hi[16];
    uint loop_cnt = 0u;
    bool has_call = false;
    for (uint pc = 0u; pc < live; pc++) {
        ulong w = scratch_code[base + pc];
        uint op = opt_op(w);
        if (op == OP_CALL || op == OP_EXTERN_CALL) has_call = true;
        if (op == OP_JMP || op == OP_JZ || op == OP_JNZ || op == OP_CMP_JZ || op == OP_TBZ) {
            int t = int(pc) + opt_imm(w);
            if (t >= 0 && uint(t) <= pc && loop_cnt < 16u) {
                loop_lo[loop_cnt] = ushort(t);
                loop_hi[loop_cnt] = ushort(pc);
                loop_cnt++;
            }
        }
    }

    uint pinned_bits[8];
    uint used_bits[8];
    ushort reg_weight[256];
    for (uint i = 0u; i < 8u; i++) {
        pinned_bits[i] = 0u;
        used_bits[i] = 0u;
    }
    for (uint r = 0u; r < 256u; r++) {
        reg_weight[r] = 0;
    }
    for (uint r = 0u; r < fn.param_count && r < 256u; r++) {
        opt_set_bit(pinned_bits, r);
        opt_set_bit(used_bits, r);
    }
    for (uint pc = 0u; pc < live; pc++) {
        uint depth = 0u;
        for (uint lk = 0u; lk < loop_cnt; lk++) {
            if (uint(loop_lo[lk]) <= pc && pc <= uint(loop_hi[lk])) depth++;
        }
        uint d = (depth < 3u) ? depth : 3u;
        uint w_pc = 1u << (d * 3u);
        ulong w = scratch_code[base + pc];
        uint op = opt_op(w);
        uint a = opt_a(w);
        uint b = opt_b(w);
        uint c = opt_c(w);
        int imm = opt_imm(w);
        if (op == OP_CALL || op == OP_EXTERN_CALL) {
            if (c >= 2u) {
                for (uint k = 0u; k < c && (b + k) < 256u; k++) {
                    opt_set_bit(pinned_bits, b + k);
                    opt_set_bit(used_bits, b + k);
                    uint s = uint(reg_weight[b + k]) + w_pc;
                    reg_weight[b + k] = ushort(s > 65000u ? 65000u : s);
                }
            } else if (c == 1u) {
                opt_set_bit(used_bits, b);
                uint s = uint(reg_weight[b]) + w_pc;
                reg_weight[b] = ushort(s > 65000u ? 65000u : s);
            }
        }
        switch (op) {
            case OP_JMP: case OP_RET_VOID: case OP_TRAP: break;
            case OP_LOAD_IMM: case OP_LOAD_HI32: case OP_JZ: case OP_JNZ: case OP_TBZ:
            case OP_RET: case OP_ALLOCA: case OP_RODATA_ADDR: {
                opt_set_bit(used_bits, a);
                uint sa = uint(reg_weight[a]) + w_pc;
                reg_weight[a] = ushort(sa > 65000u ? 65000u : sa);
                break;
            }
            case OP_MOV: case OP_NEG: case OP_NOT: case OP_BIT_NOT: case OP_BOOL_NORM:
            case OP_LOAD64: case OP_STORE64: case OP_LOAD8: case OP_ADD_IMM:
            case OP_FNEG: case OP_FSQRT: case OP_FABS: case OP_FFLOOR: case OP_FCEIL: case OP_FROUND: case OP_FTRUNC:
            case OP_I64_TO_F64: case OP_U64_TO_F64: case OP_F64_TO_I64: case OP_F64_TO_U64:
            case OP_SHL_IMM: case OP_SHR_IMM: case OP_LSHR_IMM: case OP_AND_MASK: case OP_ROR_IMM:
            case OP_CLZ: case OP_CTZ: case OP_BSWAP: case OP_POPCNT: case OP_UDIV_IMM: case OP_UMOD_IMM: {
                opt_set_bit(used_bits, a); opt_set_bit(used_bits, b);
                uint sa = uint(reg_weight[a]) + w_pc;
                reg_weight[a] = ushort(sa > 65000u ? 65000u : sa);
                uint sb = uint(reg_weight[b]) + w_pc;
                reg_weight[b] = ushort(sb > 65000u ? 65000u : sb);
                break;
            }
            case OP_STORE8:
            case OP_BOUNDS_CHK: {
                opt_set_bit(used_bits, a);
                uint sa = uint(reg_weight[a]) + w_pc;
                reg_weight[a] = ushort(sa > 65000u ? 65000u : sa);
                if (c == 0u) {
                    opt_set_bit(used_bits, b);
                    uint sb = uint(reg_weight[b]) + w_pc;
                    reg_weight[b] = ushort(sb > 65000u ? 65000u : sb);
                }
                break;
            }
            case OP_CMP_JZ: {
                opt_set_bit(used_bits, a);
                uint sa = uint(reg_weight[a]) + w_pc;
                reg_weight[a] = ushort(sa > 65000u ? 65000u : sa);
                if ((c & CMP_FLAG_IMM8) == 0u) {
                    opt_set_bit(used_bits, b);
                    uint sb = uint(reg_weight[b]) + w_pc;
                    reg_weight[b] = ushort(sb > 65000u ? 65000u : sb);
                }
                break;
            }
            case OP_STORE_IDX64:
            case OP_STORE_IDX8: {
                opt_set_bit(used_bits, a); opt_set_bit(used_bits, b);
                uint sa = uint(reg_weight[a]) + w_pc;
                reg_weight[a] = ushort(sa > 65000u ? 65000u : sa);
                uint sb = uint(reg_weight[b]) + w_pc;
                reg_weight[b] = ushort(sb > 65000u ? 65000u : sb);
                if (imm == 0) {
                    opt_set_bit(used_bits, c);
                    uint sc = uint(reg_weight[c]) + w_pc;
                    reg_weight[c] = ushort(sc > 65000u ? 65000u : sc);
                }
                break;
            }
            case OP_CALL: case OP_EXTERN_CALL: {
                opt_set_bit(used_bits, a);
                uint sa = uint(reg_weight[a]) + w_pc;
                reg_weight[a] = ushort(sa > 65000u ? 65000u : sa);
                break;
            }
            case OP_MADD: case OP_MSUB: case OP_FMADD: case OP_SELECT: {
                uint d = as_type<uint>(imm) & 0xFFu;
                opt_set_bit(used_bits, a); opt_set_bit(used_bits, b); opt_set_bit(used_bits, c); opt_set_bit(used_bits, d);
                uint sa = uint(reg_weight[a]) + w_pc; reg_weight[a] = ushort(sa > 65000u ? 65000u : sa);
                uint sb = uint(reg_weight[b]) + w_pc; reg_weight[b] = ushort(sb > 65000u ? 65000u : sb);
                uint sc = uint(reg_weight[c]) + w_pc; reg_weight[c] = ushort(sc > 65000u ? 65000u : sc);
                uint sd = uint(reg_weight[d]) + w_pc; reg_weight[d] = ushort(sd > 65000u ? 65000u : sd);
                break;
            }
            case OP_CMP_SELECT: {
                uint u = as_type<uint>(imm);
                uint lhs = u & 0xFFu;
                uint rhs = (u >> 8) & 0xFFu;
                uint fl = (u >> 16) & 0xFFu;
                opt_set_bit(used_bits, a); opt_set_bit(used_bits, b); opt_set_bit(used_bits, c); opt_set_bit(used_bits, lhs);
                uint sa = uint(reg_weight[a]) + w_pc; reg_weight[a] = ushort(sa > 65000u ? 65000u : sa);
                uint sb = uint(reg_weight[b]) + w_pc; reg_weight[b] = ushort(sb > 65000u ? 65000u : sb);
                uint sc = uint(reg_weight[c]) + w_pc; reg_weight[c] = ushort(sc > 65000u ? 65000u : sc);
                uint sl = uint(reg_weight[lhs]) + w_pc; reg_weight[lhs] = ushort(sl > 65000u ? 65000u : sl);
                if ((fl & CMP_FLAG_IMM8) == 0u) {
                    opt_set_bit(used_bits, rhs);
                    uint sr = uint(reg_weight[rhs]) + w_pc; reg_weight[rhs] = ushort(sr > 65000u ? 65000u : sr);
                }
                break;
            }
            default: {
                opt_set_bit(used_bits, a); opt_set_bit(used_bits, b); opt_set_bit(used_bits, c);
                uint sa = uint(reg_weight[a]) + w_pc; reg_weight[a] = ushort(sa > 65000u ? 65000u : sa);
                uint sb = uint(reg_weight[b]) + w_pc; reg_weight[b] = ushort(sb > 65000u ? 65000u : sb);
                uint sc = uint(reg_weight[c]) + w_pc; reg_weight[c] = ushort(sc > 65000u ? 65000u : sc);
                break;
            }
        }
    }

    uchar remap[256];
    for (uint r = 0u; r < 256u; r++) remap[r] = uchar(r);
    uint compact_max_plus1 = max(fn.param_count, 1u);
    bool any_remapped = false;
    bool colored = false;

    if (live <= 256u && max_reg_plus1 <= 64u) {
        ulong live_in[256];
        for (uint i = 0u; i < live; i++) live_in[i] = 0ul;
        bool converged = false;
        for (uint iter = 0u; iter < 24u; iter++) {
            bool changed = false;
            for (uint k = 0u; k < live; k++) {
                uint i = (live - 1u) - k;
                ulong w = scratch_code[base + i];
                ulong out = opt_live_out_at(scratch_code, base, live, i, live_in);
                ulong in_s = (out & ~opt_insn_def_mask64(w)) | opt_insn_use_mask64(w);
                if (in_s != live_in[i]) {
                    live_in[i] = in_s;
                    changed = true;
                }
            }
            if (!changed) {
                converged = true;
                break;
            }
        }
        if (converged) {
            ulong cross_mask = 0ul;
            ulong fp_used = 0ul;
            ulong int_used = 0ul;
            for (uint i = 0u; i < live; i++) {
                ulong w = scratch_code[base + i];
                uint op = opt_op(w);
                opt_accum_fp_int_masks64(w, fp_used, int_used);
                if (op == OP_CALL || op == OP_EXTERN_CALL) {
                    ulong out = (i + 1u < live) ? live_in[i + 1u] : 0ul;
                    cross_mask |= (out & ~opt_bit64(opt_a(w)));
                }
            }
            ulong pure_fp_mask = fp_used & ~int_used;
            ulong adj[64];
            for (uint r = 0u; r < 64u; r++) adj[r] = 0ul;
            uint p_lim = (fn.param_count < 64u) ? fn.param_count : 64u;
            ulong param_mask = (p_lim >= 64u) ? ~0ul : ((1ul << p_lim) - 1ul);
            ulong entry_live = live_in[0] | param_mask;
            for (uint r = 0u; r < 64u; r++) {
                if (((entry_live >> r) & 1ul) != 0ul) adj[r] |= (entry_live & ~(1ul << r));
            }
            for (uint i = 0u; i < live; i++) {
                ulong w = scratch_code[base + i];
                uint op = opt_op(w);
                uint b = opt_b(w);
                ulong in_m = live_in[i];
                for (uint r = 0u; r < 64u; r++) {
                    if (((in_m >> r) & 1ul) != 0ul) adj[r] |= (in_m & ~(1ul << r));
                }
                ulong def_m = opt_insn_def_mask64(w);
                if (def_m != 0ul) {
                    ulong out_m = opt_live_out_at(scratch_code, base, live, i, live_in);
                    ulong eff_out = ((op == OP_MOV) ? (out_m & ~opt_bit64(b)) : out_m) | def_m;
                    for (uint d = 0u; d < 64u; d++) {
                        if (((def_m >> d) & 1ul) != 0ul) adj[d] |= (eff_out & ~(1ul << d));
                    }
                    for (uint u = 0u; u < 64u; u++) {
                        if (((eff_out >> u) & 1ul) != 0ul) adj[u] |= (def_m & ~(1ul << u));
                    }
                }
            }

            ulong color_members[64];
            for (uint c = 0u; c < 64u; c++) color_members[c] = 0ul;
            ulong color_fp = 0ul;
            ulong color_nonfp = 0ul;
            ulong color_cross = 0ul;
            ulong color_noncross = 0ul;
            ulong done_mask = 0ul;
            uint unpinned_cnt = 0u;
            for (uint r = 0u; r < 64u; r++) {
                if (!opt_is_bit(used_bits, r)) continue;
                if (opt_is_bit(pinned_bits, r)) {
                    done_mask |= (1ul << r);
                    color_members[r] |= (1ul << r);
                    if (((pure_fp_mask >> r) & 1ul) != 0ul) color_fp |= (1ul << r);
                    else color_nonfp |= (1ul << r);
                    if (has_call) {
                        if (((cross_mask >> r) & 1ul) != 0ul) color_cross |= (1ul << r);
                        else color_noncross |= (1ul << r);
                    }
                    if (r + 1u > compact_max_plus1) compact_max_plus1 = r + 1u;
                } else {
                    unpinned_cnt++;
                }
            }
            for (uint step = 0u; step < unpinned_cnt; step++) {
                uint best_r = 64u;
                bool best_cross = false;
                uint best_w = 0u;
                for (uint r = 0u; r < 64u; r++) {
                    if (!opt_is_bit(used_bits, r) || ((done_mask >> r) & 1ul) != 0ul) continue;
                    bool rc = has_call && (((cross_mask >> r) & 1ul) != 0ul);
                    uint rw = uint(reg_weight[r]);
                    if (best_r == 64u || (rc && !best_cross) || (rc == best_cross && rw > best_w)) {
                        best_r = r;
                        best_cross = rc;
                        best_w = rw;
                    }
                }
                if (best_r >= 64u) break;
                bool r_fp = (((pure_fp_mask >> best_r) & 1ul) != 0ul);
                uint chosen = 64u;
                for (uint c = 0u; c < 64u; c++) {
                    if ((adj[best_r] & color_members[c]) != 0ul) continue;
                    if (r_fp && (((color_nonfp >> c) & 1ul) != 0ul)) continue;
                    if (!r_fp && (((color_fp >> c) & 1ul) != 0ul)) continue;
                    if (has_call) {
                        if (best_cross && (((color_noncross >> c) & 1ul) != 0ul)) continue;
                        if (!best_cross && (((color_cross >> c) & 1ul) != 0ul)) continue;
                        if (!best_cross && r_fp && c < fn.param_count) continue;
                    }
                    chosen = c;
                    break;
                }
                if (chosen >= 64u) chosen = best_r;
                done_mask |= (1ul << best_r);
                color_members[chosen] |= (1ul << best_r);
                if (r_fp) color_fp |= (1ul << chosen);
                else color_nonfp |= (1ul << chosen);
                if (has_call) {
                    if (best_cross) color_cross |= (1ul << chosen);
                    else color_noncross |= (1ul << chosen);
                }
                remap[best_r] = uchar(chosen);
                if (chosen != best_r) any_remapped = true;
                if (chosen + 1u > compact_max_plus1) compact_max_plus1 = chosen + 1u;
            }
            colored = true;
        }
    }

    if (!colored) {
        uint done_bits[8];
        uint taken_slots[8];
        for (uint i = 0u; i < 8u; i++) {
            done_bits[i] = pinned_bits[i];
            taken_slots[i] = pinned_bits[i];
        }
        uint unpinned_cnt = 0u;
        for (uint r = 0u; r < 256u; r++) {
            if (opt_is_bit(used_bits, r)) {
                if (opt_is_bit(pinned_bits, r)) {
                    if (r + 1u > compact_max_plus1) compact_max_plus1 = r + 1u;
                } else {
                    unpinned_cnt++;
                }
            }
        }
        uint next_free = 0u;
        for (uint step = 0u; step < unpinned_cnt; step++) {
            uint best_r = 256u;
            uint best_w = 0u;
            for (uint r = 0u; r < 256u; r++) {
                if (!opt_is_bit(used_bits, r) || opt_is_bit(done_bits, r)) continue;
                uint rw = uint(reg_weight[r]);
                if (best_r == 256u || rw > best_w) {
                    best_r = r;
                    best_w = rw;
                }
            }
            if (best_r >= 256u) break;
            while (next_free < 256u && opt_is_bit(taken_slots, next_free)) next_free++;
            if (next_free >= 256u) break;
            uint nr = next_free;
            opt_set_bit(done_bits, best_r);
            opt_set_bit(taken_slots, nr);
            next_free++;
            remap[best_r] = uchar(nr);
            if (nr != best_r) any_remapped = true;
            if (nr + 1u > compact_max_plus1) compact_max_plus1 = nr + 1u;
        }
    }

    if (any_remapped || compact_max_plus1 < max_reg_plus1) {
        for (uint pc = 0u; pc < live; pc++) {
            ulong w = scratch_code[base + pc];
            uint op = opt_op(w);
            uint a = opt_a(w);
            uint b = opt_b(w);
            uint c = opt_c(w);
            int imm = opt_imm(w);
            switch (op) {
                case OP_JMP: case OP_RET_VOID: case OP_TRAP: break;
                case OP_LOAD_IMM: case OP_LOAD_HI32: case OP_JZ: case OP_JNZ: case OP_TBZ:
                case OP_RET: case OP_ALLOCA: case OP_RODATA_ADDR:
                    a = uint(remap[a]); break;
                case OP_MOV: case OP_NEG: case OP_NOT: case OP_BIT_NOT: case OP_BOOL_NORM:
                case OP_LOAD64: case OP_STORE64: case OP_LOAD8: case OP_ADD_IMM:
                case OP_FNEG: case OP_FSQRT: case OP_FABS: case OP_FFLOOR: case OP_FCEIL: case OP_FROUND: case OP_FTRUNC:
                case OP_I64_TO_F64: case OP_U64_TO_F64: case OP_F64_TO_I64: case OP_F64_TO_U64:
                case OP_SHL_IMM: case OP_SHR_IMM: case OP_LSHR_IMM: case OP_AND_MASK: case OP_ROR_IMM:
                case OP_CLZ: case OP_CTZ: case OP_BSWAP: case OP_POPCNT: case OP_UDIV_IMM: case OP_UMOD_IMM:
                    a = uint(remap[a]); b = uint(remap[b]); break;
                case OP_STORE8:
                case OP_BOUNDS_CHK:
                    a = uint(remap[a]);
                    if (c == 0u) b = uint(remap[b]);
                    break;
                case OP_CMP_JZ:
                    a = uint(remap[a]);
                    if ((c & CMP_FLAG_IMM8) == 0u) b = uint(remap[b]);
                    break;
                case OP_STORE_IDX64:
                case OP_STORE_IDX8:
                    a = uint(remap[a]); b = uint(remap[b]);
                    if (imm == 0) c = uint(remap[c]);
                    break;
                case OP_CALL: case OP_EXTERN_CALL:
                    a = uint(remap[a]);
                    if (c == 1u) b = uint(remap[b]);
                    break;
                case OP_MADD: case OP_MSUB: case OP_FMADD: case OP_SELECT:
                    a = uint(remap[a]); b = uint(remap[b]); c = uint(remap[c]);
                    imm = int(uint(remap[as_type<uint>(imm) & 0xFFu]));
                    break;
                case OP_CMP_SELECT: {
                    uint u = as_type<uint>(imm);
                    uint lhs = uint(remap[u & 0xFFu]);
                    uint rhs_raw = (u >> 8) & 0xFFu;
                    uint fl = (u >> 16) & 0xFFu;
                    uint rhs = ((fl & CMP_FLAG_IMM8) == 0u) ? uint(remap[rhs_raw]) : rhs_raw;
                    a = uint(remap[a]); b = uint(remap[b]); c = uint(remap[c]);
                    imm = int(lhs | (rhs << 8) | (fl << 16));
                    break;
                }
                default:
                    a = uint(remap[a]); b = uint(remap[b]); c = uint(remap[c]);
                    break;
            }
            scratch_code[base + pc] = encode_insn(op, a, b, c, imm);
        }
        max_reg_plus1 = compact_max_plus1;
    }

    return min(max_reg_plus1, 256u);
}
