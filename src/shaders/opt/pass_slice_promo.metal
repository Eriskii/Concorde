// Pass 2a-pre: Read-only fat-pointer slice-header parameter promotion (`LOAD64 [param + 0/8]`).

__attribute__((noinline))
static uint opt_pass_slice_header_promo(
    device ulong* scratch_code,
    uint          base,
    uint          n,
    uint          scratch_cap,
    OptFnMeta     fn
) {
    uint block0_end = n;
    bool has_call_24a = false;
    bool backedge_to_0 = false;
    for (uint pc = 0u; pc < n; pc++) {
        ulong w = scratch_code[base + pc];
        uint op = opt_op(w);
        if (op == OP_CALL || op == OP_EXTERN_CALL) {
            has_call_24a = true;
            break;
        }
        if (op == OP_JMP || op == OP_JZ || op == OP_JNZ || op == OP_CMP_JZ || op == OP_TBZ) {
            if (pc + 1u < block0_end) block0_end = pc + 1u;
            int t = int(pc) + opt_imm(w);
            if (t <= 0) {
                backedge_to_0 = true;
            } else if (uint(t) < block0_end) {
                block0_end = uint(t);
            }
        } else if (op == OP_RET || op == OP_RET_VOID || op == OP_TRAP) {
            if (pc + 1u < block0_end) block0_end = pc + 1u;
        }
    }
    if (!has_call_24a && !backedge_to_0 && block0_end >= 2u) {
        uint max_reg_24a = opt_scan_max_reg_plus1(scratch_code, base, n, fn.param_count);
        uint p_lim = (fn.param_count < 8u) ? fn.param_count : 8u;
        for (uint p = 0u; p < p_lim; p++) {
            bool p_ok = true;
            uint n_ld0 = 0u;
            uint n_ld8 = 0u;
            uint first_pc0 = 0xFFFFFFFFu;
            uint first_pc8 = 0xFFFFFFFFu;
            bool used_as_slice = false;
            uint last_ptr_reg = 255u;
            uint last_len_reg = 255u;
            for (uint pc = 0u; pc < n; pc++) {
                ulong w = scratch_code[base + pc];
                uint op = opt_op(w);
                if (op == OP_NOP) continue;
                uint a = opt_a(w);
                uint b = opt_b(w);
                uint c = opt_c(w);
                int imm = opt_imm(w);
                if (opt_insn_def(w) == p || (op == OP_LOAD_HI32 && a == p)) {
                    p_ok = false;
                    break;
                }
                if (opt_insn_reads(w, p)) {
                    if (op == OP_LOAD64 && b == p && a != p && (imm == 0 || imm == 8)) {
                        if (imm == 0) {
                            n_ld0++;
                            if (pc < block0_end && first_pc0 == 0xFFFFFFFFu) first_pc0 = pc;
                            last_ptr_reg = a;
                        } else {
                            n_ld8++;
                            if (pc < block0_end && first_pc8 == 0xFFFFFFFFu) first_pc8 = pc;
                            last_len_reg = a;
                        }
                    } else {
                        p_ok = false;
                        break;
                    }
                } else {
                    if (last_ptr_reg != 255u) {
                        if (((op == OP_LOAD_IDX64 || op == OP_LOAD_IDX8) && b == last_ptr_reg) ||
                            ((op == OP_STORE_IDX64 || op == OP_STORE_IDX8) && a == last_ptr_reg) ||
                            (op == OP_MADD && (as_type<uint>(imm) & 0xFFu) == last_ptr_reg) ||
                            (op == OP_ADD_SHL && b == last_ptr_reg) ||
                            (op == OP_ADD && (b == last_ptr_reg || c == last_ptr_reg))) {
                            used_as_slice = true;
                        }
                        if (opt_insn_def(w) == last_ptr_reg) last_ptr_reg = 255u;
                    }
                    if (last_len_reg != 255u) {
                        if (op == OP_BOUNDS_CHK && c == 0u && b == last_len_reg) {
                            used_as_slice = true;
                        }
                        if (opt_insn_def(w) == last_len_reg) last_len_reg = 255u;
                    }
                }
            }
            if (!p_ok || !used_as_slice || n_ld0 == 0u || n_ld8 == 0u || (n_ld0 + n_ld8) < 3u) {
                continue;
            }
            // Opt v14-A: Hoist-insert missing half of slice header right next to entry-block load.
            if (first_pc0 == 0xFFFFFFFFu && n_ld0 >= 2u && first_pc8 < block0_end &&
                n + 1u <= scratch_cap && n + 1u <= OPT_MAX_FN_INSNS && max_reg_24a < OPT_TRACK_REGS) {
                uint r_hold = max_reg_24a;
                max_reg_24a++;
                uint ins_pc = first_pc8;
                ulong carry = encode_insn(OP_LOAD64, r_hold, p, 0u, 0);
                for (uint i = ins_pc; i <= n; i++) {
                    ulong tmp = (i < n) ? scratch_code[base + i] : 0UL;
                    scratch_code[base + i] = carry;
                    carry = tmp;
                }
                n++;
                block0_end++;
                first_pc8++;
                for (uint pc = ins_pc + 1u; pc < n; pc++) {
                    ulong w = scratch_code[base + pc];
                    if (opt_op(w) == OP_LOAD64 && opt_b(w) == p && opt_imm(w) == 0) {
                        scratch_code[base + pc] = encode_insn(OP_MOV, opt_a(w), r_hold, 0u, 0);
                    }
                }
            } else if (first_pc8 == 0xFFFFFFFFu && n_ld8 >= 2u && first_pc0 < block0_end &&
                       n + 1u <= scratch_cap && n + 1u <= OPT_MAX_FN_INSNS && max_reg_24a < OPT_TRACK_REGS) {
                uint r_hold = max_reg_24a;
                max_reg_24a++;
                uint ins_pc = first_pc0;
                ulong carry = encode_insn(OP_LOAD64, r_hold, p, 0u, 8);
                for (uint i = ins_pc; i <= n; i++) {
                    ulong tmp = (i < n) ? scratch_code[base + i] : 0UL;
                    scratch_code[base + i] = carry;
                    carry = tmp;
                }
                n++;
                block0_end++;
                first_pc0++;
                for (uint pc = ins_pc + 1u; pc < n; pc++) {
                    ulong w = scratch_code[base + pc];
                    if (opt_op(w) == OP_LOAD64 && opt_b(w) == p && opt_imm(w) == 8) {
                        scratch_code[base + pc] = encode_insn(OP_MOV, opt_a(w), r_hold, 0u, 0);
                    }
                }
            }
            uint slot_pc[2];
            int  slot_off[2];
            uint slot_cnt = 0u;
            if (first_pc0 < block0_end && n_ld0 >= 2u) {
                slot_pc[slot_cnt] = first_pc0;
                slot_off[slot_cnt] = 0;
                slot_cnt++;
            }
            if (first_pc8 < block0_end && n_ld8 >= 2u) {
                slot_pc[slot_cnt] = first_pc8;
                slot_off[slot_cnt] = 8;
                slot_cnt++;
            }
            if (slot_cnt == 2u && slot_pc[1] < slot_pc[0]) {
                uint tp = slot_pc[0]; slot_pc[0] = slot_pc[1]; slot_pc[1] = tp;
                int  to = slot_off[0]; slot_off[0] = slot_off[1]; slot_off[1] = to;
            }
            for (uint si = 0u; si < slot_cnt; si++) {
                uint pc_first = slot_pc[si];
                int off = slot_off[si];
                ulong fw = scratch_code[base + pc_first];
                if (opt_op(fw) != OP_LOAD64 || opt_b(fw) != p || opt_imm(fw) != off) continue;
                uint d_first = opt_a(fw);
                uint r_hold = 255u;
                if (d_first >= fn.param_count && d_first < OPT_TRACK_REGS) {
                    bool single_ok = true;
                    for (uint q = 0u; q < n; q++) {
                        if (q == pc_first) continue;
                        ulong qw = scratch_code[base + q];
                        if (opt_insn_def(qw) == d_first || (opt_op(qw) == OP_LOAD_HI32 && opt_a(qw) == d_first)) {
                            single_ok = false;
                            break;
                        }
                        if (q < pc_first && opt_insn_reads(qw, d_first)) {
                            single_ok = false;
                            break;
                        }
                    }
                    if (single_ok) r_hold = d_first;
                }
                if (r_hold == 255u && max_reg_24a < OPT_TRACK_REGS) {
                    uint redef_pc = 0xFFFFFFFFu;
                    for (uint q = pc_first + 1u; q < block0_end; q++) {
                        ulong qw = scratch_code[base + q];
                        if (opt_op(qw) == OP_LOAD_HI32 && opt_a(qw) == d_first) {
                            redef_pc = 0xFFFFFFFFu;
                            break;
                        }
                        if (opt_insn_def(qw) == d_first) {
                            redef_pc = q;
                            break;
                        }
                    }
                    if (redef_pc != 0xFFFFFFFFu) {
                        r_hold = max_reg_24a;
                        max_reg_24a++;
                        scratch_code[base + pc_first] = encode_insn(OP_LOAD64, r_hold, p, 0u, off);
                        for (uint q = pc_first + 1u; q <= redef_pc; q++) {
                            scratch_code[base + q] = opt_replace_reg_reads(scratch_code[base + q], d_first, r_hold);
                        }
                    }
                }
                if (r_hold != 255u) {
                    for (uint pc = pc_first + 1u; pc < n; pc++) {
                        ulong w = scratch_code[base + pc];
                        if (opt_op(w) == OP_LOAD64 && opt_b(w) == p && opt_imm(w) == off) {
                            scratch_code[base + pc] = encode_insn(OP_MOV, opt_a(w), r_hold, 0u, 0);
                        }
                    }
                }
            }
        }
    }
    return n;
}
