// Per-iteration optimizer state and select-diamond matcher (1:1 mirror of `state.rs`).

struct OptSelectMatch {
    uint dst;
    uint true_v;
    uint false_v;
    uint t_pc;
    uint jmp_pc; // 0xFFFFFFFFu for 1-arm guarded MOV
    uint fv_pc;  // 0xFFFFFFFFu for 1-arm guarded MOV
    uint m_pc;
};

__attribute__((noinline))
static bool opt_match_select_diamond(
    device const ulong* code,
    uint                base,
    uint                n,
    thread const uint*  target_bits,
    uint                jpc,
    thread OptSelectMatch& out
) {
    ulong jw = code[base + jpc];
    uint jop = opt_op(jw);
    if (jop != OP_JZ && jop != OP_JNZ) return false;
    int tgt = int(jpc) + opt_imm(jw);
    if (tgt <= int(jpc) || uint(tgt) > n) return false;
    uint tgt_u = uint(tgt);
    uint t_pc = jpc + 1u;
    while (t_pc < tgt_u && opt_op(code[base + t_pc]) == OP_NOP && !opt_is_bit(target_bits, t_pc)) {
        t_pc++;
    }
    if (t_pc >= tgt_u || opt_is_bit(target_bits, t_pc)) return false;
    ulong tw = code[base + t_pc];
    uint top = opt_op(tw);
    if (top == OP_RET) {
        // Tail-return select diamond: `JZ/JNZ cond -> tgt_u; RET ta; [dead JMP]; tgt_u: RET fa`
        for (uint q = t_pc + 1u; q < tgt_u; q++) {
            uint qop = opt_op(code[base + q]);
            if ((qop != OP_NOP && qop != OP_JMP) || opt_is_bit(target_bits, q)) return false;
        }
        if (tgt_u >= n) return false;
        uint fv_pc = tgt_u;
        while (fv_pc < n && opt_op(code[base + fv_pc]) == OP_NOP && (fv_pc == tgt_u || !opt_is_bit(target_bits, fv_pc))) {
            fv_pc++;
        }
        if (fv_pc >= n || (fv_pc != tgt_u && opt_is_bit(target_bits, fv_pc))) return false;
        ulong fw = code[base + fv_pc];
        if (opt_op(fw) != OP_RET) return false;
        bool sole_pred = true;
        for (uint q = 0u; q < n; q++) {
            if (q == jpc) continue;
            ulong qw = code[base + q];
            uint qop = opt_op(qw);
            if ((qop == OP_JMP || qop == OP_JZ || qop == OP_JNZ || qop == OP_CMP_JZ || qop == OP_TBZ) && int(q) + opt_imm(qw) == tgt) {
                sole_pred = false;
                break;
            }
        }
        uint ta_r = opt_a(tw);
        uint fa_r = opt_a(fw);
        uint tv = (jop == OP_JZ) ? ta_r : fa_r;
        uint fv = (jop == OP_JZ) ? fa_r : ta_r;
        out.dst = tv;
        out.true_v = tv;
        out.false_v = fv;
        out.t_pc = t_pc;
        out.jmp_pc = 0xFFFFFFFEu; // sentinel: tail-return select
        out.fv_pc = sole_pred ? fv_pc : 0xFFFFFFFFu;
        out.m_pc = sole_pred ? (fv_pc + 1u) : tgt_u;
        return true;
    }
    if (top != OP_MOV) return false;
    uint ta = opt_a(tw);
    uint tb = opt_b(tw);

    uint p2 = t_pc + 1u;
    while (p2 < tgt_u && opt_op(code[base + p2]) == OP_NOP && !opt_is_bit(target_bits, p2)) {
        p2++;
    }
    if (p2 == tgt_u) {
        out.dst = ta;
        out.true_v = (jop == OP_JZ) ? tb : ta;
        out.false_v = (jop == OP_JZ) ? ta : tb;
        out.t_pc = t_pc;
        out.jmp_pc = 0xFFFFFFFFu;
        out.fv_pc = 0xFFFFFFFFu;
        out.m_pc = tgt_u;
        return true;
    }
    if (opt_is_bit(target_bits, p2) || tgt_u >= n) return false;
    ulong j2w = code[base + p2];
    if (opt_op(j2w) != OP_JMP) return false;
    int m_i = int(p2) + opt_imm(j2w);
    if (m_i <= tgt || uint(m_i) > n) return false;
    uint m_u = uint(m_i);
    for (uint q = p2 + 1u; q < tgt_u; q++) {
        if (opt_op(code[base + q]) != OP_NOP || opt_is_bit(target_bits, q)) return false;
    }
    for (uint q = 0u; q < n; q++) {
        if (q == jpc) continue;
        ulong qw = code[base + q];
        uint qop = opt_op(qw);
        if ((qop == OP_JMP || qop == OP_JZ || qop == OP_JNZ || qop == OP_CMP_JZ || qop == OP_TBZ) && int(q) + opt_imm(qw) == tgt) {
            return false;
        }
    }
    uint fv_pc = tgt_u;
    while (fv_pc < m_u && opt_op(code[base + fv_pc]) == OP_NOP && (fv_pc == tgt_u || !opt_is_bit(target_bits, fv_pc))) {
        fv_pc++;
    }
    if (fv_pc >= m_u || (fv_pc != tgt_u && opt_is_bit(target_bits, fv_pc))) return false;
    ulong fw = code[base + fv_pc];
    if (opt_op(fw) != OP_MOV || opt_a(fw) != ta) return false;
    uint fb = opt_b(fw);
    for (uint q = fv_pc + 1u; q < m_u; q++) {
        if (opt_op(code[base + q]) != OP_NOP || opt_is_bit(target_bits, q)) return false;
    }
    out.dst = ta;
    out.true_v = (jop == OP_JZ) ? tb : fb;
    out.false_v = (jop == OP_JZ) ? fb : tb;
    out.t_pc = t_pc;
    out.jmp_pc = p2;
    out.fv_pc = fv_pc;
    out.m_pc = m_u;
    return true;
}

struct OptIterState {
    uint        leader_bits[64];
    uint        target_bits[64];
    uint        single_const_bits[2];
    ulong       single_const_val[OPT_TRACK_REGS];
    uint        const_bits[2];
    long        const_val[OPT_TRACK_REGS];
    uint        copy_bits[2];
    uchar       copy_src[OPT_TRACK_REGS];
    uint        ub_bits[2];
    ulong       ub_excl[OPT_TRACK_REGS];
    uchar       zero_hi[OPT_TRACK_REGS];
    uchar       shift_kind[OPT_TRACK_REGS];
    uchar       shift_src[OPT_TRACK_REGS];
    uchar       shift_amt[OPT_TRACK_REGS];
    ushort      shift_src_mod[OPT_TRACK_REGS];
    uint        add_bits[2];
    uchar       add_lhs[OPT_TRACK_REGS];
    uchar       add_rhs[OPT_TRACK_REGS];
    ushort      add_lhs_mod[OPT_TRACK_REGS];
    ushort      add_rhs_mod[OPT_TRACK_REGS];
    ushort      last_mod_pc[OPT_TRACK_REGS];
    ushort      use_cnt[256];
    OptMemState mem;
    uint        last_mul_pc;
    uint        last_mul_dst;
    uint        last_mul_b;
    uint        last_mul_c;
    uint        prev_mul_pc;
    uint        prev_mul_dst;
    uint        prev_mul_b;
    uint        prev_mul_c;
    uint        iter_idx;
    uint        entry_end_pc;
    uchar       backedge_to_0;
    ushort      last_def_pc[OPT_TRACK_REGS];
    uchar       entry_chk_cnt;
    uchar       entry_chk_a[4];
    uchar       entry_chk_b[4];
};

inline void opt_clear_forward_state(thread OptIterState& st) {
    st.const_bits[0] = 0u; st.const_bits[1] = 0u;
    st.copy_bits[0]  = 0u; st.copy_bits[1]  = 0u;
    st.ub_bits[0]    = 0u; st.ub_bits[1]    = 0u;
    st.add_bits[0]   = 0u; st.add_bits[1]   = 0u;
    for (uint r = 0u; r < OPT_TRACK_REGS; r++) {
        st.zero_hi[r] = 0;
        st.shift_kind[r] = 0;
        st.last_mod_pc[r] = 0;
    }
    opt_mem_clear_all(st.mem);
    st.last_mul_pc = 0xFFFFFFFFu;
}

inline bool opt_has_entry_chk(thread const OptIterState& st, uint a, uint b) {
    for (uint i = 0u; i < uint(st.entry_chk_cnt); i++) {
        if (uint(st.entry_chk_a[i]) == a && uint(st.entry_chk_b[i]) == b) return true;
    }
    return false;
}

inline bool opt_has_transitive_entry_chk(thread const OptIterState& st, uint x, uint b) {
    for (uint i = 0u; i < uint(st.entry_chk_cnt); i++) {
        if (uint(st.entry_chk_b[i]) == b && opt_mem_has_chk(st.mem, x, 0, uint(st.entry_chk_a[i]), 0, 0)) {
            return true;
        }
    }
    return false;
}

inline void opt_record_entry_chk(thread OptIterState& st, uint a, uint b) {
    if (st.entry_chk_cnt < 4 && !opt_has_entry_chk(st, a, b)) {
        uint idx = uint(st.entry_chk_cnt);
        st.entry_chk_a[idx] = uchar(a);
        st.entry_chk_b[idx] = uchar(b);
        st.entry_chk_cnt = uchar(idx + 1u);
    }
}

inline bool opt_try_fuse_tbz(
    device ulong*        scratch_code,
    uint                 base,
    uint                 n,
    uint                 pc,
    uint                 a,
    uint                 src,
    uint                 bit,
    thread const OptIterState& st,
    thread uint&         out_next_pc
) {
    if (st.iter_idx < 2u) return false;
    uint next_pc = pc + 1u;
    while (next_pc < n && opt_op(scratch_code[base + next_pc]) == OP_NOP && !opt_is_bit(st.leader_bits, next_pc)) {
        next_pc++;
    }
    if (next_pc >= n || opt_is_bit(st.leader_bits, next_pc)) return false;
    ulong nw = scratch_code[base + next_pc];
    uint nop = opt_op(nw);
    uint na = opt_a(nw);
    uint nb = opt_b(nw);
    uint nc = opt_c(nw);
    int jrel = opt_imm(nw);
    bool is_nz = false;
    OptSelectMatch sm_chk;
    if ((nop == OP_JZ || nop == OP_JNZ) && na == a &&
        !opt_match_select_diamond(scratch_code, base, n, st.target_bits, next_pc, sm_chk)) {
        is_nz = (nop == OP_JNZ);
    } else if (nop == OP_CMP_JZ && na == a &&
               (nc & (CMP_FLAG_FLOAT | CMP_FLAG_IMM_SH12)) == 0u &&
               (nc & CMP_FLAG_IMM8) != 0u && nb == 0u &&
               ((nc & 7u) == CMP_COND_EQ || (nc & 7u) == CMP_COND_NE)) {
        bool jump_if_zero = (((nc & 7u) == CMP_COND_NE) != ((nc & CMP_FLAG_JNZ) != 0u));
        is_nz = !jump_if_zero;
    } else {
        return false;
    }
    int jtgt = int(next_pc) + jrel;
    bool dead_after = (st.use_cnt[a] == 1u) || (
        jtgt >= 0 && uint(jtgt) < n &&
        opt_is_dead_from(scratch_code, base, n, st.leader_bits, next_pc + 1u, a) &&
        opt_is_dead_from(scratch_code, base, n, st.leader_bits, uint(jtgt), a)
    );
    if (!dead_after) return false;
    scratch_code[base + next_pc] = encode_insn(OP_TBZ, src, bit & 63u, is_nz ? 1u : 0u, jrel);
    scratch_code[base + pc] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
    out_next_pc = next_pc;
    return true;
}

__attribute__((noinline))
static bool opt_is_and_mask_redundant(
    device const ulong*        scratch_code,
    uint                       base,
    uint                       n,
    uint                       pc,
    uint                       a,
    uint                       k,
    thread const OptIterState& st
) {
    uint cur_pc = pc;
    uint cur_r = a;
    for (uint hop = 0u; hop < 4u; hop++) {
        uint u_pc = cur_pc + 1u;
        uint steps = 0u;
        uint first_non_nop = 0xFFFFFFFFu;
        uint found_u = 0xFFFFFFFFu;
        while (u_pc < n && steps < 20u && !opt_is_bit(st.leader_bits, u_pc)) {
            ulong uw = scratch_code[base + u_pc];
            uint uop = opt_op(uw);
            if (uop == OP_NOP) { u_pc++; continue; }
            steps++;
            if (first_non_nop == 0xFFFFFFFFu) first_non_nop = u_pc;
            if (opt_insn_reads(uw, cur_r)) { found_u = u_pc; break; }
            if (opt_insn_def(uw) == cur_r || uop == OP_JMP || uop == OP_JZ || uop == OP_JNZ ||
                uop == OP_CMP_JZ || uop == OP_TBZ || uop == OP_RET || uop == OP_RET_VOID || uop == OP_TRAP) {
                break;
            }
            u_pc++;
        }
        if (found_u == 0xFFFFFFFFu) return false;
        ulong uw = scratch_code[base + found_u];
        uint uop = opt_op(uw), ua = opt_a(uw), ub = opt_b(uw), uc = opt_c(uw);
        int uimm = opt_imm(uw);
        if (opt_insn_def(uw) != cur_r &&
            !opt_is_dead_from(scratch_code, base, n, st.leader_bits, found_u + 1u, cur_r)) {
            return false;
        }
        if (uop == OP_AND_MASK && ub == cur_r) {
            uint mk = as_type<uint>(uimm);
            mk = (mk < 1u) ? 1u : ((mk > 63u) ? 63u : mk);
            if (mk <= k) return true;
        }
        if (k >= 8u && ((uop == OP_STORE8 && ub == cur_r && ua != cur_r) ||
                        (uop == OP_STORE_IDX8 && uimm == 0 && uc == cur_r && ua != cur_r && ub != cur_r))) {
            return true;
        }
        if (k >= 32u && uop == OP_ROR_IMM && uc != 0u && ub == cur_r) {
            return true;
        }
        if (hop == 0u && uop == OP_BIT_AND && found_u == first_non_nop) {
            uint other = (ub == cur_r && uc != cur_r) ? uc : ((uc == cur_r && ub != cur_r) ? ub : 0xFFFFFFFFu);
            if (other < OPT_TRACK_REGS && st.zero_hi[other] != 0 && uint(st.zero_hi[other]) <= k) {
                return true;
            }
        }
        if (uop == OP_ADD || uop == OP_SUB || uop == OP_MUL ||
            uop == OP_BIT_AND || uop == OP_BIT_OR || uop == OP_BIT_XOR ||
            uop == OP_MOV || uop == OP_NEG || uop == OP_BIT_NOT ||
            uop == OP_ADD_IMM || uop == OP_SHL_IMM) {
            cur_r = ua;
            cur_pc = found_u;
            continue;
        }
        return false;
    }
    return false;
}
