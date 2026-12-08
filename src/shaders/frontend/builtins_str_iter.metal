// Emit next-line scan for `for line in s.lines()`, writing `{ptr, len}` into `r_var` and returning exit_jmp PC.
__attribute__((noinline))
static uint fe_emit_str_lines_step(
    thread FeState& st,
    uchar           r_ptr,
    uchar           r_len,
    uchar           r_pos,
    uchar           r_var
) {
    uchar r_cmp = fe_alloc_temp(st);
    uchar r_start = fe_alloc_temp(st);
    uchar r_end = fe_alloc_temp(st);
    uchar r_b = fe_alloc_temp(st);
    uchar r_k = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_pos), uint(r_len), 0));
    uint exit_jmp = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));

    fe_emit(st, encode_insn(OP_MOV, uint(r_start), uint(r_pos), 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_k), 0u, 0u, 10)); // '\n'
    uint scan_pc = st.pc;
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_pos), uint(r_len), 0));
    uint j_scan_eof = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b), uint(r_ptr), uint(r_pos), 0));
    fe_emit(st, encode_insn(OP_EQ, uint(r_cmp), uint(r_b), uint(r_k), 0));
    uint j_scan_nl = st.pc;
    fe_emit(st, encode_insn(OP_JNZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_pos), uint(r_pos), 0u, 1));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(scan_pc) - int(st.pc)));
    fe_patch_jmp(st, j_scan_eof, st.pc);
    fe_patch_jmp(st, j_scan_nl, st.pc);

    fe_emit(st, encode_insn(OP_MOV, uint(r_end), uint(r_pos), 0u, 0));
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_pos), uint(r_len), 0));
    uint j_no_nl = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_pos), uint(r_pos), 0u, 1));
    fe_emit(st, encode_insn(OP_UGT, uint(r_cmp), uint(r_end), uint(r_start), 0));
    uint j_no_cr = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    uchar r_prev = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_prev), uint(r_end), 0u, -1));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b), uint(r_ptr), uint(r_prev), 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_k), 0u, 0u, 13)); // '\r'
    fe_emit(st, encode_insn(OP_EQ, uint(r_cmp), uint(r_b), uint(r_k), 0));
    fe_emit(st, encode_insn(OP_SELECT, uint(r_end), uint(r_prev), uint(r_end), int(r_cmp)));
    fe_patch_jmp(st, j_no_nl, st.pc);
    fe_patch_jmp(st, j_no_cr, st.pc);

    uchar r_lp = fe_alloc_temp(st);
    uchar r_ll = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_ADD, uint(r_lp), uint(r_ptr), uint(r_start), 0));
    fe_emit(st, encode_insn(OP_SUB, uint(r_ll), uint(r_end), uint(r_start), 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(r_var), uint(r_lp), 0u, 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(r_var), uint(r_ll), 0u, 8));
    return exit_jmp;
}

// Emit next-word scan for `for w in s.split_whitespace()`, writing `{ptr, len}` into `r_var` and returning exit_jmp PC.
__attribute__((noinline))
static uint fe_emit_str_ws_step(
    thread FeState& st,
    uchar           r_ptr,
    uchar           r_len,
    uchar           r_pos,
    uchar           r_var
) {
    uchar r_cmp = fe_alloc_temp(st);
    uchar r_b = fe_alloc_temp(st);
    uchar r_sp = fe_alloc_temp(st);
    uchar r_c5 = fe_alloc_temp(st);
    uchar r_t1 = fe_alloc_temp(st);
    uchar r_t2 = fe_alloc_temp(st);
    uchar r_start = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_sp), 0u, 0u, 32)); // ' '
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_c5), 0u, 0u, 5));  // 9..=13 (\t,\n,\x0b,\x0c,\r)

    // Skip leading ASCII whitespace
    uint skip_pc = st.pc;
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_pos), uint(r_len), 0));
    uint j_skip_eof = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b), uint(r_ptr), uint(r_pos), 0));
    fe_emit(st, encode_insn(OP_EQ, uint(r_t1), uint(r_b), uint(r_sp), 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_t2), uint(r_b), 0u, -9));
    fe_emit(st, encode_insn(OP_ULT, uint(r_t2), uint(r_t2), uint(r_c5), 0));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_cmp), uint(r_t1), uint(r_t2), 0));
    uint j_skip_nonws = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_pos), uint(r_pos), 0u, 1));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(skip_pc) - int(st.pc)));
    fe_patch_jmp(st, j_skip_eof, st.pc);
    fe_patch_jmp(st, j_skip_nonws, st.pc);

    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_pos), uint(r_len), 0));
    uint exit_jmp = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));

    // Scan contiguous non-whitespace word
    fe_emit(st, encode_insn(OP_MOV, uint(r_start), uint(r_pos), 0u, 0));
    uint word_pc = st.pc;
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_pos), uint(r_len), 0));
    uint j_word_eof = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b), uint(r_ptr), uint(r_pos), 0));
    fe_emit(st, encode_insn(OP_EQ, uint(r_t1), uint(r_b), uint(r_sp), 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_t2), uint(r_b), 0u, -9));
    fe_emit(st, encode_insn(OP_ULT, uint(r_t2), uint(r_t2), uint(r_c5), 0));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_cmp), uint(r_t1), uint(r_t2), 0));
    uint j_word_ws = st.pc;
    fe_emit(st, encode_insn(OP_JNZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_pos), uint(r_pos), 0u, 1));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(word_pc) - int(st.pc)));
    fe_patch_jmp(st, j_word_eof, st.pc);
    fe_patch_jmp(st, j_word_ws, st.pc);

    uchar r_wp = fe_alloc_temp(st);
    uchar r_wl = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_ADD, uint(r_wp), uint(r_ptr), uint(r_start), 0));
    fe_emit(st, encode_insn(OP_SUB, uint(r_wl), uint(r_pos), uint(r_start), 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(r_var), uint(r_wp), 0u, 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(r_var), uint(r_wl), 0u, 8));
    return exit_jmp;
}

// Emit next UTF-8 codepoint decode for `for ch in s.chars()`, writing `char` (`u32`) into `r_var` and returning exit_jmp PC.
__attribute__((noinline))
static uint fe_emit_str_chars_step(
    thread FeState& st,
    uchar           r_ptr,
    uchar           r_len,
    uchar           r_pos,
    uchar           r_var,
    bool            spill_scalar
) {
    uchar r_cmp = fe_alloc_temp(st);
    uchar r_b0 = fe_alloc_temp(st);
    uchar r_k = fe_alloc_temp(st);
    uchar r_cp = fe_alloc_temp(st);
    uchar r_b1 = fe_alloc_temp(st);
    uchar r_m3f = fe_alloc_temp(st);

    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_pos), uint(r_len), 0));
    uint exit_jmp = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));

    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b0), uint(r_ptr), uint(r_pos), 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_k), 0u, 0u, 0x80));
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_b0), uint(r_k), 0));
    uint j_non_ascii = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    // 1-byte ASCII
    fe_emit(st, encode_insn(OP_MOV, uint(r_cp), uint(r_b0), 0u, 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_pos), uint(r_pos), 0u, 1));
    uint j_done1 = st.pc;
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));

    fe_patch_jmp(st, j_non_ascii, st.pc);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_m3f), 0u, 0u, 0x3F));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_k), 0u, 0u, 0xE0));
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_b0), uint(r_k), 0));
    uint j_not2 = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    // 2-byte UTF-8
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_k), 0u, 0u, 0x1F));
    fe_emit(st, encode_insn(OP_BIT_AND, uint(r_cp), uint(r_b0), uint(r_k), 0));
    fe_emit(st, encode_insn(OP_SHL_IMM, uint(r_cp), uint(r_cp), 0u, 6));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_pos), uint(r_pos), 0u, 1));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b1), uint(r_ptr), uint(r_pos), 0));
    fe_emit(st, encode_insn(OP_BIT_AND, uint(r_b1), uint(r_b1), uint(r_m3f), 0));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_cp), uint(r_cp), uint(r_b1), 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_pos), uint(r_pos), 0u, 1));
    uint j_done2 = st.pc;
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));

    fe_patch_jmp(st, j_not2, st.pc);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_k), 0u, 0u, 0xF0));
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_b0), uint(r_k), 0));
    uint j_not3 = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    // 3-byte UTF-8
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_k), 0u, 0u, 0x0F));
    fe_emit(st, encode_insn(OP_BIT_AND, uint(r_cp), uint(r_b0), uint(r_k), 0));
    fe_emit(st, encode_insn(OP_SHL_IMM, uint(r_cp), uint(r_cp), 0u, 6));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_pos), uint(r_pos), 0u, 1));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b1), uint(r_ptr), uint(r_pos), 0));
    fe_emit(st, encode_insn(OP_BIT_AND, uint(r_b1), uint(r_b1), uint(r_m3f), 0));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_cp), uint(r_cp), uint(r_b1), 0));
    fe_emit(st, encode_insn(OP_SHL_IMM, uint(r_cp), uint(r_cp), 0u, 6));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_pos), uint(r_pos), 0u, 1));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b1), uint(r_ptr), uint(r_pos), 0));
    fe_emit(st, encode_insn(OP_BIT_AND, uint(r_b1), uint(r_b1), uint(r_m3f), 0));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_cp), uint(r_cp), uint(r_b1), 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_pos), uint(r_pos), 0u, 1));
    uint j_done3 = st.pc;
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));

    fe_patch_jmp(st, j_not3, st.pc);
    // 4-byte UTF-8
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_k), 0u, 0u, 0x07));
    fe_emit(st, encode_insn(OP_BIT_AND, uint(r_cp), uint(r_b0), uint(r_k), 0));
    fe_emit(st, encode_insn(OP_SHL_IMM, uint(r_cp), uint(r_cp), 0u, 6));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_pos), uint(r_pos), 0u, 1));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b1), uint(r_ptr), uint(r_pos), 0));
    fe_emit(st, encode_insn(OP_BIT_AND, uint(r_b1), uint(r_b1), uint(r_m3f), 0));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_cp), uint(r_cp), uint(r_b1), 0));
    fe_emit(st, encode_insn(OP_SHL_IMM, uint(r_cp), uint(r_cp), 0u, 6));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_pos), uint(r_pos), 0u, 1));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b1), uint(r_ptr), uint(r_pos), 0));
    fe_emit(st, encode_insn(OP_BIT_AND, uint(r_b1), uint(r_b1), uint(r_m3f), 0));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_cp), uint(r_cp), uint(r_b1), 0));
    fe_emit(st, encode_insn(OP_SHL_IMM, uint(r_cp), uint(r_cp), 0u, 6));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_pos), uint(r_pos), 0u, 1));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b1), uint(r_ptr), uint(r_pos), 0));
    fe_emit(st, encode_insn(OP_BIT_AND, uint(r_b1), uint(r_b1), uint(r_m3f), 0));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_cp), uint(r_cp), uint(r_b1), 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_pos), uint(r_pos), 0u, 1));

    fe_patch_jmp(st, j_done1, st.pc);
    fe_patch_jmp(st, j_done2, st.pc);
    fe_patch_jmp(st, j_done3, st.pc);
    if (spill_scalar) {
        fe_emit(st, encode_insn(OP_STORE64, uint(r_var), uint(r_cp), 0u, 0));
    } else {
        fe_emit(st, encode_insn(OP_MOV, uint(r_var), uint(r_cp), 0u, 0));
    }
    return exit_jmp;
}

// Emit next-token scan for `for part in s.split(pat)`, writing `{ptr, len}` into `r_var` and returning exit_jmp PC.
__attribute__((noinline))
static uint fe_emit_str_split_step(
    thread FeState& st,
    uchar           r_ptr,
    uchar           r_len,
    uchar           r_pos,
    uchar           r_pat_hdr,
    uchar           r_var
) {
    uchar r_pp = fe_alloc_temp(st);
    uchar r_pl = fe_alloc_temp(st);
    uchar r_cmp = fe_alloc_temp(st);
    uchar r_len_p1 = fe_alloc_temp(st);
    uchar r_max_pos = fe_alloc_temp(st);
    fe_emit(st, encode_insn(OP_LOAD64, uint(r_pp), uint(r_pat_hdr), 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD64, uint(r_pl), uint(r_pat_hdr), 0u, 8));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_len_p1), uint(r_len), 0u, 1));
    fe_emit(st, encode_insn(OP_SELECT, uint(r_max_pos), uint(r_len), uint(r_len_p1), int(r_pl)));
    fe_emit(st, encode_insn(OP_ULE, uint(r_cmp), uint(r_pos), uint(r_max_pos), 0));
    uint exit_jmp = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));

    uchar r_out_p = fe_alloc_temp(st);
    uchar r_out_l = fe_alloc_temp(st);
    uchar r_start = fe_alloc_temp(st);
    uchar r_scan = fe_alloc_temp(st);
    uchar r_lim = fe_alloc_temp(st);
    uchar r_j = fe_alloc_temp(st);
    uchar r_idx = fe_alloc_temp(st);
    uchar r_b1 = fe_alloc_temp(st);
    uchar r_b2 = fe_alloc_temp(st);

    uint j_nonempty = st.pc;
    fe_emit(st, encode_insn(OP_JNZ, uint(r_pl), 0u, 0u, 0));

    // Empty pattern `s.split("")`: leading "", each UTF-8 char, trailing ""
    uint j_emp_nz = st.pc;
    fe_emit(st, encode_insn(OP_JNZ, uint(r_pos), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_MOV, uint(r_out_p), uint(r_ptr), 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_out_l), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_pos), 0u, 0u, 1));
    uint j_emp_done0 = st.pc;
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));

    fe_patch_jmp(st, j_emp_nz, st.pc);
    fe_emit(st, encode_insn(OP_ULE, uint(r_cmp), uint(r_pos), uint(r_len), 0));
    uint j_emp_char = st.pc;
    fe_emit(st, encode_insn(OP_JNZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_ADD, uint(r_out_p), uint(r_ptr), uint(r_len), 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_out_l), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_pos), uint(r_len), 0u, 2));
    uint j_emp_done1 = st.pc;
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));

    fe_patch_jmp(st, j_emp_char, st.pc);
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_start), uint(r_pos), 0u, -1));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b1), uint(r_ptr), uint(r_start), 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_out_l), 0u, 0u, 1));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_b2), 0u, 0u, 0x80));
    fe_emit(st, encode_insn(OP_UGE, uint(r_cmp), uint(r_b1), uint(r_b2), 0));
    fe_emit(st, encode_insn(OP_ADD, uint(r_out_l), uint(r_out_l), uint(r_cmp), 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_b2), 0u, 0u, 0xE0));
    fe_emit(st, encode_insn(OP_UGE, uint(r_cmp), uint(r_b1), uint(r_b2), 0));
    fe_emit(st, encode_insn(OP_ADD, uint(r_out_l), uint(r_out_l), uint(r_cmp), 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_b2), 0u, 0u, 0xF0));
    fe_emit(st, encode_insn(OP_UGE, uint(r_cmp), uint(r_b1), uint(r_b2), 0));
    fe_emit(st, encode_insn(OP_ADD, uint(r_out_l), uint(r_out_l), uint(r_cmp), 0));
    fe_emit(st, encode_insn(OP_ADD, uint(r_out_p), uint(r_ptr), uint(r_start), 0));
    fe_emit(st, encode_insn(OP_ADD, uint(r_pos), uint(r_pos), uint(r_out_l), 0));
    uint j_emp_done2 = st.pc;
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));

    // Non-empty delimiter scan
    fe_patch_jmp(st, j_nonempty, st.pc);
    fe_emit(st, encode_insn(OP_MOV, uint(r_start), uint(r_pos), 0u, 0));
    fe_emit(st, encode_insn(OP_UGE, uint(r_cmp), uint(r_len), uint(r_pl), 0));
    uint j_tail_short = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_SUB, uint(r_lim), uint(r_len), uint(r_pl), 0));
    fe_emit(st, encode_insn(OP_MOV, uint(r_scan), uint(r_pos), 0u, 0));

    uint outer_pc = st.pc;
    fe_emit(st, encode_insn(OP_ULE, uint(r_cmp), uint(r_scan), uint(r_lim), 0));
    uint j_tail_eof = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));

    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_j), 0u, 0u, 0));
    uint inner_pc = st.pc;
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_j), uint(r_pl), 0));
    uint j_matched = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_ADD, uint(r_idx), uint(r_scan), uint(r_j), 0));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b1), uint(r_ptr), uint(r_idx), 0));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b2), uint(r_pp), uint(r_j), 0));
    fe_emit(st, encode_insn(OP_EQ, uint(r_cmp), uint(r_b1), uint(r_b2), 0));
    uint j_mismatch = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_j), uint(r_j), 0u, 1));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(inner_pc) - int(st.pc)));

    fe_patch_jmp(st, j_mismatch, st.pc);
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_scan), uint(r_scan), 0u, 1));
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, int(outer_pc) - int(st.pc)));

    fe_patch_jmp(st, j_matched, st.pc);
    fe_emit(st, encode_insn(OP_ADD, uint(r_out_p), uint(r_ptr), uint(r_start), 0));
    fe_emit(st, encode_insn(OP_SUB, uint(r_out_l), uint(r_scan), uint(r_start), 0));
    fe_emit(st, encode_insn(OP_ADD, uint(r_pos), uint(r_scan), uint(r_pl), 0));
    uint j_found_done = st.pc;
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));

    fe_patch_jmp(st, j_tail_short, st.pc);
    fe_patch_jmp(st, j_tail_eof, st.pc);
    fe_emit(st, encode_insn(OP_ADD, uint(r_out_p), uint(r_ptr), uint(r_start), 0));
    fe_emit(st, encode_insn(OP_SUB, uint(r_out_l), uint(r_len), uint(r_start), 0));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_pos), uint(r_len), 0u, 1));

    fe_patch_jmp(st, j_emp_done0, st.pc);
    fe_patch_jmp(st, j_emp_done1, st.pc);
    fe_patch_jmp(st, j_emp_done2, st.pc);
    fe_patch_jmp(st, j_found_done, st.pc);
    fe_emit(st, encode_insn(OP_STORE64, uint(r_var), uint(r_out_p), 0u, 0));
    fe_emit(st, encode_insn(OP_STORE64, uint(r_var), uint(r_out_l), 0u, 8));
    return exit_jmp;
}


__attribute__((noinline))
static uint fe_emit_str_chars_rev_step(
    thread FeState& st,
    uchar           r_ptr,
    uchar           r_pos,
    uchar           r_var,
    bool            spill_scalar
) {
    uint exit_jmp = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_pos), 0u, 0u, 0));

    uchar r_c0 = fe_alloc_temp(st);
    uchar r_80 = fe_alloc_temp(st);
    uchar r_b0 = fe_alloc_temp(st);
    uchar r_t  = fe_alloc_temp(st);
    uchar r_cmp = fe_alloc_temp(st);
    uchar r_k  = fe_alloc_temp(st);
    uchar r_cp = fe_alloc_temp(st);
    uchar r_b1 = fe_alloc_temp(st);
    uchar r_m3f = fe_alloc_temp(st);
    uchar r_p  = fe_alloc_temp(st);

    // Walk back past UTF-8 continuation bytes `(b & 0xC0) == 0x80` to the leading byte.
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_c0), 0u, 0u, 0xC0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_80), 0u, 0u, 0x80));
    uint back_pc = st.pc;
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_pos), uint(r_pos), 0u, -1));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b0), uint(r_ptr), uint(r_pos), 0));
    fe_emit(st, encode_insn(OP_BIT_AND, uint(r_t), uint(r_b0), uint(r_c0), 0));
    fe_emit(st, encode_insn(OP_EQ, uint(r_cmp), uint(r_t), uint(r_80), 0));
    fe_emit(st, encode_insn(OP_JNZ, uint(r_cmp), 0u, 0u, int(back_pc) - int(st.pc)));

    // Decode 1/2/3/4-byte UTF-8 starting at `r_pos` using temp cursor `r_p` (keeps `r_pos` at char start!).
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_b0), uint(r_80), 0));
    uint j_non_ascii = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_MOV, uint(r_cp), uint(r_b0), 0u, 0));
    uint j_done1 = st.pc;
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));

    fe_patch_jmp(st, j_non_ascii, st.pc);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_m3f), 0u, 0u, 0x3F));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_k), 0u, 0u, 0xE0));
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_b0), uint(r_k), 0));
    uint j_not2 = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_k), 0u, 0u, 0x1F));
    fe_emit(st, encode_insn(OP_BIT_AND, uint(r_cp), uint(r_b0), uint(r_k), 0));
    fe_emit(st, encode_insn(OP_SHL_IMM, uint(r_cp), uint(r_cp), 0u, 6));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_p), uint(r_pos), 0u, 1));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b1), uint(r_ptr), uint(r_p), 0));
    fe_emit(st, encode_insn(OP_BIT_AND, uint(r_b1), uint(r_b1), uint(r_m3f), 0));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_cp), uint(r_cp), uint(r_b1), 0));
    uint j_done2 = st.pc;
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));

    fe_patch_jmp(st, j_not2, st.pc);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_k), 0u, 0u, 0xF0));
    fe_emit(st, encode_insn(OP_ULT, uint(r_cmp), uint(r_b0), uint(r_k), 0));
    uint j_not3 = st.pc;
    fe_emit(st, encode_insn(OP_JZ, uint(r_cmp), 0u, 0u, 0));
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_k), 0u, 0u, 0x0F));
    fe_emit(st, encode_insn(OP_BIT_AND, uint(r_cp), uint(r_b0), uint(r_k), 0));
    fe_emit(st, encode_insn(OP_SHL_IMM, uint(r_cp), uint(r_cp), 0u, 6));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_p), uint(r_pos), 0u, 1));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b1), uint(r_ptr), uint(r_p), 0));
    fe_emit(st, encode_insn(OP_BIT_AND, uint(r_b1), uint(r_b1), uint(r_m3f), 0));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_cp), uint(r_cp), uint(r_b1), 0));
    fe_emit(st, encode_insn(OP_SHL_IMM, uint(r_cp), uint(r_cp), 0u, 6));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_p), uint(r_pos), 0u, 2));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b1), uint(r_ptr), uint(r_p), 0));
    fe_emit(st, encode_insn(OP_BIT_AND, uint(r_b1), uint(r_b1), uint(r_m3f), 0));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_cp), uint(r_cp), uint(r_b1), 0));
    uint j_done3 = st.pc;
    fe_emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));

    fe_patch_jmp(st, j_not3, st.pc);
    fe_emit(st, encode_insn(OP_LOAD_IMM, uint(r_k), 0u, 0u, 0x07));
    fe_emit(st, encode_insn(OP_BIT_AND, uint(r_cp), uint(r_b0), uint(r_k), 0));
    fe_emit(st, encode_insn(OP_SHL_IMM, uint(r_cp), uint(r_cp), 0u, 6));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_p), uint(r_pos), 0u, 1));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b1), uint(r_ptr), uint(r_p), 0));
    fe_emit(st, encode_insn(OP_BIT_AND, uint(r_b1), uint(r_b1), uint(r_m3f), 0));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_cp), uint(r_cp), uint(r_b1), 0));
    fe_emit(st, encode_insn(OP_SHL_IMM, uint(r_cp), uint(r_cp), 0u, 6));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_p), uint(r_pos), 0u, 2));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b1), uint(r_ptr), uint(r_p), 0));
    fe_emit(st, encode_insn(OP_BIT_AND, uint(r_b1), uint(r_b1), uint(r_m3f), 0));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_cp), uint(r_cp), uint(r_b1), 0));
    fe_emit(st, encode_insn(OP_SHL_IMM, uint(r_cp), uint(r_cp), 0u, 6));
    fe_emit(st, encode_insn(OP_ADD_IMM, uint(r_p), uint(r_pos), 0u, 3));
    fe_emit(st, encode_insn(OP_LOAD_IDX8, uint(r_b1), uint(r_ptr), uint(r_p), 0));
    fe_emit(st, encode_insn(OP_BIT_AND, uint(r_b1), uint(r_b1), uint(r_m3f), 0));
    fe_emit(st, encode_insn(OP_BIT_OR, uint(r_cp), uint(r_cp), uint(r_b1), 0));

    fe_patch_jmp(st, j_done1, st.pc);
    fe_patch_jmp(st, j_done2, st.pc);
    fe_patch_jmp(st, j_done3, st.pc);
    if (spill_scalar) {
        fe_emit(st, encode_insn(OP_STORE64, uint(r_var), uint(r_cp), 0u, 0));
    } else {
        fe_emit(st, encode_insn(OP_MOV, uint(r_var), uint(r_cp), 0u, 0));
    }
    return exit_jmp;
}

