// Pass 4: Pinned-aware frequency + cross-call liveness guided register compaction.

__attribute__((noinline))
static uint opt_pass_regalloc(
    device ulong* scratch_code,
    uint          base,
    uint          live,
    uint          max_reg_plus1,
    OptFnMeta     fn
) {
    // 4. Pinned-aware frequency + cross-call liveness guided register compaction.
    ushort loop_lo[16];
    ushort loop_hi[16];
    uint loop_cnt = 0u;
    bool has_user_call = false;
    bool has_call = false;
    for (uint pc = 0u; pc < live; pc++) {
        ulong w = scratch_code[base + pc];
        uint op = opt_op(w);
        if (op == OP_CALL) { has_user_call = true; has_call = true; }
        else if (op == OP_EXTERN_CALL) { has_call = true; }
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
            if (uint(loop_lo[lk]) <= pc && pc <= uint(loop_hi[lk])) {
                depth++;
            }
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
            case OP_LOAD64: case OP_STORE64: case OP_LOAD8: case OP_STORE8: case OP_ADD_IMM:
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
                uint sa = uint(reg_weight[a]) + w_pc;
                reg_weight[a] = ushort(sa > 65000u ? 65000u : sa);
                uint sb = uint(reg_weight[b]) + w_pc;
                reg_weight[b] = ushort(sb > 65000u ? 65000u : sb);
                uint sc = uint(reg_weight[c]) + w_pc;
                reg_weight[c] = ushort(sc > 65000u ? 65000u : sc);
                uint sd = uint(reg_weight[d]) + w_pc;
                reg_weight[d] = ushort(sd > 65000u ? 65000u : sd);
                break;
            }
            case OP_CMP_SELECT: {
                uint u = as_type<uint>(imm);
                uint lhs = u & 0xFFu;
                uint rhs = (u >> 8) & 0xFFu;
                uint fl = (u >> 16) & 0xFFu;
                opt_set_bit(used_bits, a); opt_set_bit(used_bits, b); opt_set_bit(used_bits, c); opt_set_bit(used_bits, lhs);
                uint sa = uint(reg_weight[a]) + w_pc;
                reg_weight[a] = ushort(sa > 65000u ? 65000u : sa);
                uint sb = uint(reg_weight[b]) + w_pc;
                reg_weight[b] = ushort(sb > 65000u ? 65000u : sb);
                uint sc = uint(reg_weight[c]) + w_pc;
                reg_weight[c] = ushort(sc > 65000u ? 65000u : sc);
                uint sl = uint(reg_weight[lhs]) + w_pc;
                reg_weight[lhs] = ushort(sl > 65000u ? 65000u : sl);
                if ((fl & CMP_FLAG_IMM8) == 0u) {
                    opt_set_bit(used_bits, rhs);
                    uint sr = uint(reg_weight[rhs]) + w_pc;
                    reg_weight[rhs] = ushort(sr > 65000u ? 65000u : sr);
                }
                break;
            }
            default: {
                opt_set_bit(used_bits, a); opt_set_bit(used_bits, b); opt_set_bit(used_bits, c);
                uint sa = uint(reg_weight[a]) + w_pc;
                reg_weight[a] = ushort(sa > 65000u ? 65000u : sa);
                uint sb = uint(reg_weight[b]) + w_pc;
                reg_weight[b] = ushort(sb > 65000u ? 65000u : sb);
                uint sc = uint(reg_weight[c]) + w_pc;
                reg_weight[c] = ushort(sc > 65000u ? 65000u : sc);
                break;
            }
        }
    }

    uint cross_mask = 0u;
    uint live_in[64];
    bool liveness_ok = false;
    if (has_call && live <= 64u && max_reg_plus1 <= 32u) {
        for (uint i = 0u; i < live; i++) live_in[i] = 0u;
        bool converged = false;
        for (uint iter = 0u; iter < 16u; iter++) {
            bool changed = false;
            for (uint k = 0u; k < live; k++) {
                uint i = (live - 1u) - k;
                ulong w = scratch_code[base + i];
                uint op = opt_op(w);
                uint a = opt_a(w);
                uint b = opt_b(w);
                uint c = opt_c(w);
                int imm = opt_imm(w);
                uint out = 0u;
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
                uint in_s = out;
                uint d = opt_insn_def(w);
                if (d < 32u) in_s &= ~(1u << d);
                switch (op) {
                    case OP_NOP: case OP_LOAD_IMM: case OP_JMP: case OP_RET_VOID:
                    case OP_ALLOCA: case OP_RODATA_ADDR: case OP_TRAP:
                        break;
                    case OP_LOAD_HI32: case OP_JZ: case OP_JNZ: case OP_TBZ: case OP_RET:
                        if (a < 32u) in_s |= (1u << a);
                        break;
                    case OP_MOV: case OP_NEG: case OP_NOT: case OP_BIT_NOT: case OP_BOOL_NORM:
                    case OP_LOAD64: case OP_LOAD8: case OP_ADD_IMM:
                    case OP_FNEG: case OP_FSQRT: case OP_FABS: case OP_FFLOOR: case OP_FCEIL: case OP_FROUND: case OP_FTRUNC:
                    case OP_I64_TO_F64: case OP_U64_TO_F64: case OP_F64_TO_I64: case OP_F64_TO_U64:
                    case OP_SHL_IMM: case OP_SHR_IMM: case OP_LSHR_IMM: case OP_AND_MASK: case OP_ROR_IMM:
                    case OP_CLZ: case OP_CTZ: case OP_BSWAP: case OP_POPCNT: case OP_UDIV_IMM: case OP_UMOD_IMM:
                        if (b < 32u) in_s |= (1u << b);
                        break;
                    case OP_STORE64: case OP_STORE8:
                        if (a < 32u) in_s |= (1u << a);
                        if (b < 32u) in_s |= (1u << b);
                        break;
                    case OP_BOUNDS_CHK:
                        if (a < 32u) in_s |= (1u << a);
                        if (c == 0u && b < 32u) in_s |= (1u << b);
                        break;
                    case OP_CMP_JZ:
                        if (a < 32u) in_s |= (1u << a);
                        if ((c & CMP_FLAG_IMM8) == 0u && b < 32u) in_s |= (1u << b);
                        break;
                    case OP_STORE_IDX64:
                        if (a < 32u) in_s |= (1u << a);
                        if (b < 32u) in_s |= (1u << b);
                        if (c < 32u) in_s |= (1u << c);
                        break;
                    case OP_STORE_IDX8:
                        if (a < 32u) in_s |= (1u << a);
                        if (b < 32u) in_s |= (1u << b);
                        if (imm == 0 && c < 32u) in_s |= (1u << c);
                        break;
                    case OP_CALL: case OP_EXTERN_CALL:
                        for (uint ak = 0u; ak < c; ak++) {
                            if (b + ak < 32u) in_s |= (1u << (b + ak));
                        }
                        break;
                    case OP_MADD: case OP_MSUB: case OP_FMADD: case OP_SELECT: {
                        uint dm = as_type<uint>(imm) & 0xFFu;
                        if (b < 32u) in_s |= (1u << b);
                        if (c < 32u) in_s |= (1u << c);
                        if (dm < 32u) in_s |= (1u << dm);
                        break;
                    }
                    case OP_CMP_SELECT: {
                        uint u = as_type<uint>(imm);
                        uint lhs = u & 0xFFu;
                        uint rhs = (u >> 8) & 0xFFu;
                        uint fl = (u >> 16) & 0xFFu;
                        if (b < 32u) in_s |= (1u << b);
                        if (c < 32u) in_s |= (1u << c);
                        if (lhs < 32u) in_s |= (1u << lhs);
                        if ((fl & CMP_FLAG_IMM8) == 0u && rhs < 32u) in_s |= (1u << rhs);
                        break;
                    }
                    default:
                        if (b < 32u) in_s |= (1u << b);
                        if (c < 32u) in_s |= (1u << c);
                        break;
                }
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
            liveness_ok = true;
            for (uint i = 0u; i < live; i++) {
                ulong w = scratch_code[base + i];
                uint op = opt_op(w);
                if (op == OP_CALL || op == OP_EXTERN_CALL) {
                    uint a = opt_a(w);
                    uint out = (i + 1u < live) ? live_in[i + 1u] : 0u;
                    uint after = (a < 32u) ? (out & ~(1u << a)) : out;
                    cross_mask |= after;
                }
            }
        }
    }

    uchar remap[256];
    uint compact_max_plus1 = max(fn.param_count, 1u);
    bool any_remapped = false;
    bool use_freq_order = (!has_user_call || liveness_ok);

    if (use_freq_order) {
        uint done_bits[8];
        uint taken_slots[8];
        for (uint i = 0u; i < 8u; i++) {
            done_bits[i] = pinned_bits[i];
            taken_slots[i] = pinned_bits[i];
        }
        uint unpinned_cnt = 0u;
        for (uint r = 0u; r < 256u; r++) {
            remap[r] = uchar(r);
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
            bool best_cross = false;
            uint best_w = 0u;
            for (uint r = 0u; r < 256u; r++) {
                if (!opt_is_bit(used_bits, r) || opt_is_bit(done_bits, r)) continue;
                bool rc = (r < 32u) && (((cross_mask >> r) & 1u) != 0u);
                uint rw = uint(reg_weight[r]);
                if (best_r == 256u || (rc && !best_cross) || (rc == best_cross && rw > best_w)) {
                    best_r = r;
                    best_cross = rc;
                    best_w = rw;
                }
            }
            if (best_r >= 256u) break;
            while (next_free < 256u && opt_is_bit(taken_slots, next_free)) {
                next_free++;
            }
            if (next_free >= 256u) break;
            uint nr = next_free;
            opt_set_bit(done_bits, best_r);
            opt_set_bit(taken_slots, nr);
            next_free++;
            remap[best_r] = uchar(nr);
            if (nr != best_r) any_remapped = true;
            if (nr + 1u > compact_max_plus1) compact_max_plus1 = nr + 1u;
        }
        if (has_user_call) {
            for (uint i = 0u; i < live; i++) {
                ulong w = scratch_code[base + i];
                if (opt_op(w) == OP_CALL) {
                    uint a = opt_a(w);
                    uint b = opt_b(w);
                    uint c = opt_c(w);
                    uint out = (i + 1u < live) ? live_in[i + 1u] : 0u;
                    uint after = (a < 32u) ? (out & ~(1u << a)) : out;
                    uint new_b = (c == 1u) ? uint(remap[b]) : b;
                    for (uint r = 0u; r < 32u; r++) {
                        if (((after >> r) & 1u) != 0u && uint(remap[r]) >= new_b) {
                            use_freq_order = false;
                            break;
                        }
                    }
                    if (!use_freq_order) break;
                }
            }
        }
    }

    if (!use_freq_order) {
        uint mono_pinned[8];
        for (uint i = 0u; i < 8u; i++) mono_pinned[i] = pinned_bits[i];
        for (uint pc = 0u; pc < live; pc++) {
            ulong w = scratch_code[base + pc];
            if (opt_op(w) == OP_CALL && opt_c(w) == 1u) {
                opt_set_bit(mono_pinned, opt_b(w));
            }
        }
        uint next_free = 0u;
        compact_max_plus1 = max(fn.param_count, 1u);
        any_remapped = false;
        for (uint r = 0u; r < 256u; r++) {
            if (!opt_is_bit(used_bits, r)) {
                remap[r] = uchar(r);
            } else if (opt_is_bit(mono_pinned, r)) {
                remap[r] = uchar(r);
                if (r + 1u > compact_max_plus1) compact_max_plus1 = r + 1u;
            } else {
                while (next_free < 256u && opt_is_bit(mono_pinned, next_free)) {
                    next_free++;
                }
                uint nr = (next_free < r) ? next_free : r;
                opt_set_bit(mono_pinned, nr);
                if (nr == next_free) next_free++;
                remap[r] = uchar(nr);
                if (nr != r) any_remapped = true;
                if (nr + 1u > compact_max_plus1) compact_max_plus1 = nr + 1u;
            }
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
                case OP_LOAD64: case OP_STORE64: case OP_LOAD8: case OP_STORE8: case OP_ADD_IMM:
                case OP_FNEG: case OP_FSQRT: case OP_FABS: case OP_FFLOOR: case OP_FCEIL: case OP_FROUND: case OP_FTRUNC:
                case OP_I64_TO_F64: case OP_U64_TO_F64: case OP_F64_TO_I64: case OP_F64_TO_U64:
                case OP_SHL_IMM: case OP_SHR_IMM: case OP_LSHR_IMM: case OP_AND_MASK: case OP_ROR_IMM:
                case OP_CLZ: case OP_CTZ: case OP_BSWAP: case OP_POPCNT: case OP_UDIV_IMM: case OP_UMOD_IMM:
                    a = uint(remap[a]); b = uint(remap[b]); break;
                case OP_BOUNDS_CHK:
                    a = uint(remap[a]);
                    if (c == 0u) b = uint(remap[b]);
                    break;
                case OP_CMP_JZ:
                    a = uint(remap[a]);
                    if ((c & CMP_FLAG_IMM8) == 0u) b = uint(remap[b]);
                    break;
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
