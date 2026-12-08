// Post-CFG helper passes: loop-invariant constant hoisting, `LDP64`/`STP64` fusion, and NOP compaction.

inline uint opt_compact_nops(
    device ulong*  code,
    uint           base,
    uint           live,
    thread ushort* old_to_new
) {
    uint live2 = 0u;
    for (uint q = 0u; q < live; q++) {
        old_to_new[q] = ushort(live2);
        if (opt_op(code[base + q]) != OP_NOP) live2++;
    }
    uint out_q = 0u;
    for (uint q = 0u; q < live; q++) {
        ulong w = code[base + q];
        uint op = opt_op(w);
        if (op == OP_NOP) continue;
        if (op == OP_JMP || op == OP_JZ || op == OP_JNZ || op == OP_CMP_JZ || op == OP_TBZ) {
            int old_t = int(q) + opt_imm(w);
            uint new_t = (old_t >= 0 && uint(old_t) < live) ? uint(old_to_new[uint(old_t)]) : live2;
            w = encode_insn(op, opt_a(w), opt_b(w), opt_c(w), int(new_t) - int(out_q));
        }
        code[base + out_q++] = w;
    }
    return live2;
}

inline void opt_hoist_range_before(
    device ulong* code,
    uint          base,
    uint          live,
    uint          dst_pc,
    uint          src_pc,
    uint          back_pc,
    uint          cnt
) {
    ulong w0 = code[base + src_pc];
    ulong w1 = (cnt == 2u) ? code[base + src_pc + 1u] : 0UL;
    ulong carry = w0;
    for (uint i = dst_pc; i <= src_pc; i++) {
        ulong tmp = code[base + i];
        code[base + i] = carry;
        carry = tmp;
    }
    if (cnt == 2u) {
        ulong carry2 = w1;
        for (uint i = dst_pc + 1u; i <= src_pc + 1u; i++) {
            ulong tmp = code[base + i];
            code[base + i] = carry2;
            carry2 = tmp;
        }
    }
    for (uint new_pc = 0u; new_pc < live; new_pc++) {
        if (new_pc >= dst_pc && new_pc < dst_pc + cnt) continue;
        ulong w = code[base + new_pc];
        uint op = opt_op(w);
        if (op == OP_JMP || op == OP_JZ || op == OP_JNZ || op == OP_CMP_JZ || op == OP_TBZ) {
            uint old_pc = (new_pc >= dst_pc + cnt && new_pc < src_pc + cnt) ? (new_pc - cnt) : new_pc;
            int old_t = int(old_pc) + opt_imm(w);
            int new_t;
            if (old_t < int(dst_pc)) {
                new_t = old_t;
            } else if (old_t == int(dst_pc)) {
                new_t = (old_pc >= dst_pc && old_pc <= back_pc) ? int(dst_pc + cnt) : int(dst_pc);
            } else if (old_t < int(src_pc)) {
                new_t = old_t + int(cnt);
            } else {
                new_t = old_t;
            }
            code[base + new_pc] = encode_insn(op, opt_a(w), opt_b(w), opt_c(w), new_t - int(new_pc));
        }
    }
}

__attribute__((noinline))
static void opt_hoist_loop_consts(
    device ulong* code,
    uint          base,
    uint          live,
    uint          param_count,
    thread uint&  max_reg_plus1
) {
    if (live < 5u) return;
    bool fn_has_call = false;
    for (uint pc = 0u; pc < live; pc++) {
        uint op = opt_op(code[base + pc]);
        if (op == OP_CALL || op == OP_EXTERN_CALL) {
            fn_has_call = true;
            break;
        }
    }
    uint reg_cap = fn_has_call ? 15u : ((max_reg_plus1 > 15u) ? 25u : 15u);
    uint tgt_bits[64];
    uint hoisted = 0u;

    for (uint back_pc = 2u; back_pc < live; back_pc++) {
        if (hoisted >= 4u) break;
        ulong bw = code[base + back_pc];
        if (opt_op(bw) != OP_JMP || back_pc + 1u >= live) continue;
        int hdr_i = int(back_pc) + opt_imm(bw);
        if (hdr_i < 0) continue;
        uint hdr = uint(hdr_i);
        if (hdr + 2u > back_pc) continue;
        ulong hw = code[base + hdr];
        uint hop = opt_op(hw);
        if (!((hop == OP_CMP_JZ || hop == OP_TBZ) && int(hdr) + opt_imm(hw) == int(back_pc) + 1)) {
            continue;
        }
        bool loop_ok = true;
        for (uint q = hdr; q <= back_pc; q++) {
            uint qop = opt_op(code[base + q]);
            if (qop == OP_CALL || qop == OP_EXTERN_CALL) {
                loop_ok = false;
                break;
            }
        }
        if (!loop_ok) continue;
        for (uint k = 0u; k < 64u; k++) tgt_bits[k] = 0u;
        for (uint j = 0u; j < live; j++) {
            ulong jw = code[base + j];
            uint jop = opt_op(jw);
            if (jop == OP_JMP || jop == OP_JZ || jop == OP_JNZ || jop == OP_CMP_JZ || jop == OP_TBZ) {
                int t = int(j) + opt_imm(jw);
                if (t >= 0 && uint(t) < live) {
                    uint tu = uint(t);
                    opt_set_bit(tgt_bits, tu);
                    if ((j < hdr || j > back_pc) && tu > hdr && tu <= back_pc) {
                        loop_ok = false;
                    }
                }
            }
        }
        if (!loop_ok) continue;

        uint pc = hdr + 1u;
        bool in_prefix = true;
        while (pc < back_pc && hoisted < 4u) {
            if (opt_is_bit(tgt_bits, pc)) { in_prefix = false; pc += 1u; continue; }
            ulong w = code[base + pc];
            uint op = opt_op(w);
            uint dst = opt_a(w);
            int imm = opt_imm(w);
            if (op == OP_JMP || op == OP_JZ || op == OP_JNZ || op == OP_CMP_JZ ||
                op == OP_TBZ || op == OP_RET || op == OP_RET_VOID || op == OP_TRAP) {
                in_prefix = false;
                pc += 1u;
                continue;
            }
            bool has_hi32 = (op == OP_LOAD_IMM) && (pc + 1u < back_pc) && !opt_is_bit(tgt_bits, pc + 1u) &&
                            (opt_op(code[base + pc + 1u]) == OP_LOAD_HI32) &&
                            (opt_a(code[base + pc + 1u]) == dst);
            uint cnt = has_hi32 ? 2u : 1u;
            if (op != OP_LOAD_IMM || (!has_hi32 && imm >= 0 && imm <= 255)) {
                pc += 1u;
                continue;
            }

            bool did_hoist = false;
            if (in_prefix && dst >= param_count) {
                bool c1_ok = true;
                for (uint q = hdr; q < pc; q++) {
                    if (opt_insn_reads(code[base + q], dst)) { c1_ok = false; break; }
                }
                if (c1_ok) {
                    for (uint q = hdr; q <= back_pc; q++) {
                        ulong qw = code[base + q];
                        uint qop = opt_op(qw);
                        uint qa = opt_a(qw);
                        uint qc = opt_c(qw);
                        if (!(q >= pc && q < pc + cnt) &&
                            (opt_insn_def(qw) == dst || (qop == OP_LOAD_HI32 && qa == dst) ||
                             (qop == OP_LDP64 && (qa == dst || qc == dst)))) {
                            c1_ok = false;
                            break;
                        }
                        if (qop == OP_JMP || qop == OP_JZ || qop == OP_JNZ || qop == OP_CMP_JZ || qop == OP_TBZ) {
                            int qt = int(q) + opt_imm(qw);
                            if (qt < int(hdr) || qt > int(back_pc + 1u)) {
                                c1_ok = false;
                                break;
                            }
                        }
                    }
                }
                if (c1_ok && opt_is_dead_from(code, base, live, tgt_bits, back_pc + 1u, dst)) {
                    opt_hoist_range_before(code, base, live, hdr, pc, back_pc, cnt);
                    hdr += cnt;
                    hoisted++;
                    did_hoist = true;
                }
            }

            if (!did_hoist && max_reg_plus1 < reg_cap) {
                uint redef_pc = 0xFFFFFFFFu;
                bool c2_ok = true;
                bool any_read = false;
                for (uint q = pc + cnt; q < back_pc; q++) {
                    ulong qw = code[base + q];
                    uint qop = opt_op(qw);
                    uint qa = opt_a(qw);
                    if (qop == OP_LOAD_HI32 && qa == dst) { c2_ok = false; break; }
                    if (opt_insn_reads(qw, dst)) any_read = true;
                    if (opt_insn_def(qw) == dst) { redef_pc = q; break; }
                    if (qop == OP_RET || qop == OP_RET_VOID || qop == OP_TRAP) { c2_ok = false; break; }
                    if (qop == OP_JMP || qop == OP_JZ || qop == OP_JNZ || qop == OP_CMP_JZ || qop == OP_TBZ) {
                        int qt = int(q) + opt_imm(qw);
                        if (qt < int(pc + cnt)) { c2_ok = false; break; }
                    }
                }
                if (c2_ok && redef_pc != 0xFFFFFFFFu && any_read) {
                    bool redef_reads = opt_insn_reads(code[base + redef_pc], dst);
                    for (uint j = 0u; j < live; j++) {
                        ulong jw = code[base + j];
                        uint jop = opt_op(jw);
                        if (jop == OP_JMP || jop == OP_JZ || jop == OP_JNZ || jop == OP_CMP_JZ || jop == OP_TBZ) {
                            int jt = int(j) + opt_imm(jw);
                            bool in_reg = (j >= pc + cnt) && (j < redef_pc);
                            if (in_reg) {
                                if (jt < int(pc + cnt) || jt > int(redef_pc)) { c2_ok = false; break; }
                            } else if (jt >= int(pc + cnt) &&
                                       (jt < int(redef_pc) || (redef_reads && jt == int(redef_pc)))) {
                                c2_ok = false;
                                break;
                            }
                        }
                    }
                    if (c2_ok) {
                        uint hreg = max_reg_plus1;
                        max_reg_plus1++;
                        code[base + pc] = encode_insn(OP_LOAD_IMM, hreg, 0u, 0u, imm);
                        if (has_hi32) {
                            code[base + pc + 1u] = encode_insn(OP_LOAD_HI32, hreg, 0u, 0u, opt_imm(code[base + pc + 1u]));
                        }
                        for (uint q = pc + cnt; q <= redef_pc; q++) {
                            code[base + q] = opt_replace_reg_reads(code[base + q], dst, hreg);
                        }
                        opt_hoist_range_before(code, base, live, hdr, pc, back_pc, cnt);
                        hdr += cnt;
                        hoisted++;
                        did_hoist = true;
                    }
                }
            }

            if (did_hoist) {
                for (uint k = 0u; k < 64u; k++) tgt_bits[k] = 0u;
                for (uint j = 0u; j < live; j++) {
                    ulong jw = code[base + j];
                    uint jop = opt_op(jw);
                    if (jop == OP_JMP || jop == OP_JZ || jop == OP_JNZ || jop == OP_CMP_JZ || jop == OP_TBZ) {
                        int t = int(j) + opt_imm(jw);
                        if (t >= 0 && uint(t) < live) opt_set_bit(tgt_bits, uint(t));
                    }
                }
            }
            pc += cnt;
        }
    }
}

// Opt v9-C: Fuse adjacent `OP_LOAD64`/`OP_STORE64` pairs at offsets `(off, off+8)` into 1-insn `OP_LDP64`/`OP_STP64`.
__attribute__((noinline))
static uint opt_fuse_ldp_stp(
    device ulong*  code,
    uint           base,
    uint           live,
    thread ushort* old_to_new
) {
    if (live < 2u || live > OPT_MAX_FN_INSNS) return live;
    uint tgt_bits[64];
    for (uint i = 0u; i < 64u; i++) tgt_bits[i] = 0u;
    for (uint pc = 0u; pc < live; pc++) {
        ulong w = code[base + pc];
        uint op = opt_op(w);
        if (op == OP_JMP || op == OP_JZ || op == OP_JNZ || op == OP_CMP_JZ || op == OP_TBZ) {
            int t = int(pc) + opt_imm(w);
            if (t >= 0 && uint(t) < live) opt_set_bit(tgt_bits, uint(t));
        }
    }
    bool fused = false;
    uint pc = 0u;
    while (pc + 1u < live) {
        if (opt_is_bit(tgt_bits, pc + 1u)) {
            pc++;
            continue;
        }
        ulong w0 = code[base + pc];
        ulong w1 = code[base + pc + 1u];
        uint op0 = opt_op(w0), a0 = opt_a(w0), b0 = opt_b(w0);
        int imm0 = opt_imm(w0);
        uint op1 = opt_op(w1), a1 = opt_a(w1), b1 = opt_b(w1);
        int imm1 = opt_imm(w1);
        if (op0 == OP_LOAD64 && op1 == OP_LOAD64 && b0 == b1 && a0 != a1 && a0 != b0 && a1 != b0) {
            if (imm0 >= 0 && imm0 <= 504 && (imm0 & 7) == 0 && imm1 == imm0 + 8) {
                code[base + pc] = encode_insn(OP_LDP64, a0, b0, a1, imm0);
                code[base + pc + 1u] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                fused = true;
                pc += 2u;
                continue;
            }
            if (imm1 >= 0 && imm1 <= 504 && (imm1 & 7) == 0 && imm0 == imm1 + 8) {
                code[base + pc] = encode_insn(OP_LDP64, a1, b0, a0, imm1);
                code[base + pc + 1u] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                fused = true;
                pc += 2u;
                continue;
            }
        } else if (op0 == OP_STORE64 && op1 == OP_STORE64 && a0 == a1) {
            if (imm0 >= 0 && imm0 <= 504 && (imm0 & 7) == 0 && imm1 == imm0 + 8) {
                code[base + pc] = encode_insn(OP_STP64, a0, b0, b1, imm0);
                code[base + pc + 1u] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                fused = true;
                pc += 2u;
                continue;
            }
            if (imm1 >= 0 && imm1 <= 504 && (imm1 & 7) == 0 && imm0 == imm1 + 8) {
                code[base + pc] = encode_insn(OP_STP64, a0, b1, b0, imm1);
                code[base + pc + 1u] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                fused = true;
                pc += 2u;
                continue;
            }
        }
        pc++;
    }
    if (!fused) return live;
    return opt_compact_nops(code, base, live, old_to_new);
}

// Opt v10-C: Coalesce contiguous `MOV b+i, s+i` (`i=0..c`) runs immediately preceding
// `OP_CALL`/`OP_EXTERN_CALL(a, base=b, argc=c)` directly into `base=s` when disjoint and dead after call.
__attribute__((noinline))
static uint opt_coalesce_call_arg_runs(
    device ulong*  code,
    uint           base,
    uint           live,
    thread ushort* old_to_new
) {
    if (live < 3u || live > OPT_MAX_FN_INSNS) return live;
    uint tgt_bits[64];
    for (uint i = 0u; i < 64u; i++) tgt_bits[i] = 0u;
    for (uint pc = 0u; pc < live; pc++) {
        ulong w = code[base + pc];
        uint op = opt_op(w);
        if (op == OP_JMP || op == OP_JZ || op == OP_JNZ || op == OP_CMP_JZ || op == OP_TBZ) {
            int t = int(pc) + opt_imm(w);
            if (t >= 0 && uint(t) < live) opt_set_bit(tgt_bits, uint(t));
        }
    }
    bool changed = false;
    for (uint pc = 2u; pc < live; pc++) {
        ulong w_call = code[base + pc];
        uint op = opt_op(w_call), a = opt_a(w_call), b = opt_b(w_call), c = opt_c(w_call);
        int imm = opt_imm(w_call);
        if ((op != OP_CALL && op != OP_EXTERN_CALL) || c < 2u || pc < c) continue;
        uint run_start = pc - c;
        bool ok = true;
        for (uint q = run_start + 1u; q <= pc; q++) {
            if (opt_is_bit(tgt_bits, q)) { ok = false; break; }
        }
        if (!ok) continue;
        ulong w0 = code[base + run_start];
        if (opt_op(w0) != OP_MOV || opt_a(w0) != b || opt_b(w0) == b || opt_b(w0) + c > 255u) continue;
        uint s = opt_b(w0);
        if (!(b + c <= s || s + c <= b)) continue;
        for (uint i = 1u; i < c; i++) {
            ulong mw = code[base + run_start + i];
            if (opt_op(mw) != OP_MOV || opt_a(mw) != b + i || opt_b(mw) != s + i) {
                ok = false;
                break;
            }
        }
        if (!ok) continue;
        code[base + pc] = encode_insn(op, a, s, c, imm);
        for (uint i = 0u; i < c; i++) {
            code[base + run_start + i] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
        }
        for (uint i = 0u; i < c; i++) {
            uint r = b + i;
            if (a != r && !opt_is_dead_from(code, base, live, tgt_bits, pc + 1u, r)) {
                ok = false;
                break;
            }
        }
        if (ok) {
            changed = true;
        } else {
            code[base + pc] = w_call;
            for (uint i = 0u; i < c; i++) {
                code[base + run_start + i] = encode_insn(OP_MOV, b + i, s + i, 0u, 0);
            }
        }
    }
    if (!changed) return live;
    return opt_compact_nops(code, base, live, old_to_new);
}

// Opt v10-D: Fold loop-preheader `LOAD_IMM r_lim, C` directly into both header & inverted backedge `OP_CMP_JZ`.
__attribute__((noinline))
static uint opt_fold_loop_header_cmp_imm(
    device ulong*  code,
    uint           base,
    uint           live,
    thread ushort* old_to_new
) {
    if (live < 4u || live > OPT_MAX_FN_INSNS) return live;
    uint tgt_bits[64];
    for (uint i = 0u; i < 64u; i++) tgt_bits[i] = 0u;
    for (uint pc = 0u; pc < live; pc++) {
        ulong w = code[base + pc];
        uint op = opt_op(w);
        if (op == OP_JMP || op == OP_JZ || op == OP_JNZ || op == OP_CMP_JZ || op == OP_TBZ) {
            int t = int(pc) + opt_imm(w);
            if (t >= 0 && uint(t) < live) opt_set_bit(tgt_bits, uint(t));
        }
    }
    bool did_nop = false;
    for (uint jpc = 2u; jpc < live; jpc++) {
        ulong jw = code[base + jpc];
        uint jop = opt_op(jw), ja = opt_a(jw), jb = opt_b(jw), jc = opt_c(jw);
        int jimm = opt_imm(jw);
        if (jop != OP_CMP_JZ || jimm >= 0 || (jc & (CMP_FLAG_IMM8 | CMP_FLAG_FLOAT)) != 0u) continue;
        int body_i = int(jpc) + jimm;
        if (body_i < 1) continue;
        uint hdr = uint(body_i) - 1u;
        if (hdr == 0u || opt_is_bit(tgt_bits, hdr)) continue;
        ulong hw = code[base + hdr];
        uint hop = opt_op(hw), ha = opt_a(hw), hb = opt_b(hw), hc = opt_c(hw);
        int himm = opt_imm(hw);
        if (hop != OP_CMP_JZ || ha != ja || hb != jb || hc != (jc ^ CMP_FLAG_JNZ) ||
            int(hdr) + himm != int(jpc) + 1) {
            continue;
        }
        bool inv_ok = true;
        for (uint q = hdr; q <= jpc; q++) {
            ulong qw = code[base + q];
            uint qop = opt_op(qw), qa = opt_a(qw), qc = opt_c(qw);
            if (opt_insn_def(qw) == jb || (qop == OP_LOAD_HI32 && qa == jb) ||
                (qop == OP_LDP64 && (qa == jb || qc == jb))) {
                inv_ok = false;
                break;
            }
        }
        if (!inv_ok) continue;
        for (uint step = 1u; step <= 4u; step++) {
            if (hdr < step) break;
            uint lpc = hdr - step;
            if (step > 1u && opt_is_bit(tgt_bits, lpc + 1u)) break;
            ulong lw = code[base + lpc];
            uint lop = opt_op(lw), la = opt_a(lw), lc = opt_c(lw);
            int limm = opt_imm(lw);
            if (lop == OP_JMP || lop == OP_JZ || lop == OP_JNZ || lop == OP_CMP_JZ ||
                lop == OP_TBZ || lop == OP_RET || lop == OP_RET_VOID || lop == OP_TRAP) {
                break;
            }
            if (lop == OP_LOAD_HI32 && la == jb) break;
            if (lop == OP_LOAD_IMM && la == jb) {
                uint imm_b = 0u, imm_c = 0u;
                if (opt_try_cmp_jz_imm(hc & (7u | CMP_FLAG_UNSIGNED), long(limm), imm_b, imm_c)) {
                    code[base + hdr] = encode_insn(OP_CMP_JZ, ha, imm_b, imm_c | (hc & CMP_FLAG_JNZ), himm);
                    code[base + jpc] = encode_insn(OP_CMP_JZ, ja, imm_b, imm_c | (jc & CMP_FLAG_JNZ), jimm);
                    if (opt_is_dead_from(code, base, live, tgt_bits, lpc + 1u, jb)) {
                        code[base + lpc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                        did_nop = true;
                    }
                }
                break;
            }
            if (opt_insn_def(lw) == jb || (lop == OP_LDP64 && (la == jb || lc == jb))) break;
        }
    }
    if (!did_nop) return live;
    return opt_compact_nops(code, base, live, old_to_new);
}

// Opt v12-A: Normalize non-leaf void entry `0: CMP_JZ -> tgt(RET_VOID)` into `0: CMP_JZ(inv) -> +2; 1: RET_VOID`.
__attribute__((noinline))
static uint opt_normalize_void_shrink_wrap(
    device ulong* code,
    uint          base,
    uint          live,
    uint          param_count,
    uint          scratch_cap
) {
    if (live < 4u || live + 1u > scratch_cap || live + 1u > OPT_MAX_FN_INSNS || param_count == 0u || param_count > 8u) {
        return live;
    }
    ulong w0 = code[base];
    uint op0 = opt_op(w0), a0 = opt_a(w0), b0 = opt_b(w0), c0 = opt_c(w0);
    int imm0 = opt_imm(w0);
    uint op1 = opt_op(code[base + 1u]);
    if (op0 != OP_CMP_JZ || (c0 & (CMP_FLAG_FLOAT | CMP_FLAG_JNZ)) != 0u || a0 >= param_count ||
        ((c0 & CMP_FLAG_IMM8) == 0u && b0 >= param_count) || (imm0 == 2 && op1 == OP_RET_VOID) ||
        imm0 < 2 || uint(imm0) >= live) {
        return live;
    }
    if (opt_op(code[base + uint(imm0)]) != OP_RET_VOID) {
        return live;
    }
    bool has_call = false;
    for (uint pc = 1u; pc < live; pc++) {
        ulong w = code[base + pc];
        uint op = opt_op(w);
        if (op == OP_CALL || op == OP_EXTERN_CALL) has_call = true;
        if ((op == OP_JMP || op == OP_JZ || op == OP_JNZ || op == OP_CMP_JZ || op == OP_TBZ) &&
            int(pc) + opt_imm(w) == 0) {
            return live;
        }
    }
    if (!has_call) return live;
    for (uint k = 0u; k < live - 1u; k++) {
        uint dst = live - k;
        code[base + dst] = code[base + dst - 1u];
    }
    code[base + 1u] = encode_insn(OP_RET_VOID, 0u, 0u, 0u, 0);
    code[base] = encode_insn(OP_CMP_JZ, a0, b0, c0 ^ 1u, 2);
    return live + 1u;
}
