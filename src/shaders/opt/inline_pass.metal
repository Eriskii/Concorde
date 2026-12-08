// --- Pass O0A: Measure expanded instruction length & buffer stride (+8 TRE headroom) per function ---
kernel void opt_measure_inline(
    device const ulong*     in_code   [[buffer(0)]],
    device const OptFnMeta* fn_metas  [[buffer(1)]],
    device uint*            exp_lens  [[buffer(2)]],
    device uint*            exp_caps  [[buffer(3)]],
    constant uint&          num_fns   [[buffer(4)]],
    uint fid [[thread_position_in_grid]]
) {
    if (fid >= num_fns) return;
    OptFnMeta fn = fn_metas[fid];
    uint n = fn.old_len;
    if (n == 0u || n > OPT_MAX_INLINE_FN_INSNS) {
        exp_lens[fid] = n;
        exp_caps[fid] = n + OPT_TRE_SLACK;
        return;
    }

    uint caller_base_reg = opt_scan_max_reg_plus1(in_code, fn.old_pc, n, max(fn.param_count, fn.old_max_regs));
    uint out_len = 0u;
    bool peeled_self = false;
    for (uint pc = 0u; pc < n; pc++) {
        ulong w = in_code[fn.old_pc + pc];
        uint op = opt_op(w);
        bool did_inline = false;
        if (op == OP_CALL) {
            uint target_pc = as_type<uint>(opt_imm(w));
            uint cid = opt_find_fn_by_pc(fn_metas, num_fns, target_pc);
            if (cid != 0xFFFFFFFFu) {
                uint body_len = opt_inline_callee_body_len(in_code, fn_metas, fid, cid, pc, n, peeled_self);
                if (body_len > 0u) {
                    OptFnMeta cm = fn_metas[cid];
                    uint argc = opt_c(w);
                    uint callee_regs = opt_scan_max_reg_plus1(in_code, cm.old_pc, cm.old_len, max(cm.param_count, cm.old_max_regs));
                    uint ro_mask = opt_callee_ro_param_mask(in_code, cm.old_pc, cm.old_len, argc);
                    uint site_len = opt_inline_copy_count(argc, ro_mask) + body_len;
                    uint rem_orig = n - pc - 1u;
                    if (argc == cm.param_count &&
                        caller_base_reg + callee_regs <= 240u &&
                        out_len + site_len + rem_orig <= OPT_MAX_INLINE_FN_INSNS) {
                        out_len += site_len;
                        did_inline = true;
                        if (cid == fid) peeled_self = true;
                    }
                }
            }
        }
        if (!did_inline) {
            out_len += 1u;
        }
    }
    exp_lens[fid] = out_len;
    exp_caps[fid] = out_len + OPT_TRE_SLACK;
}

// --- Pass O0C: Splice eligible small leaf callees inline in parallel ---
kernel void opt_expand_inline(
    device const ulong*     in_code   [[buffer(0)]],
    device const OptFnMeta* fn_metas  [[buffer(1)]],
    device const uint*      exp_lens  [[buffer(2)]],
    device const uint*      exp_pcs   [[buffer(3)]],
    device ulong*           exp_code  [[buffer(4)]],
    device OptFnMeta*       exp_metas [[buffer(5)]],
    constant uint&          num_fns   [[buffer(6)]],
    uint fid [[thread_position_in_grid]]
) {
    if (fid >= num_fns) return;
    OptFnMeta fn = fn_metas[fid];
    uint n = fn.old_len;
    uint out_base = exp_pcs[fid];
    uint out_len_expected = exp_lens[fid];

    if (n == 0u || n > OPT_MAX_INLINE_FN_INSNS) {
        for (uint pc = 0u; pc < n; pc++) {
            ulong w = in_code[fn.old_pc + pc];
            if (opt_op(w) == OP_CALL) {
                uint cid = opt_find_fn_by_pc(fn_metas, num_fns, as_type<uint>(opt_imm(w)));
                if (cid != 0xFFFFFFFFu) {
                    w = (w & 0xFFFFFFFFUL) | (ulong(exp_pcs[cid]) << 32);
                }
            }
            exp_code[out_base + pc] = w;
        }
        OptFnMeta em;
        em.old_pc = out_base;
        em.old_len = n;
        em.param_count = fn.param_count;
        em.old_max_regs = fn.old_max_regs;
        exp_metas[fid] = em;
        return;
    }

    uint caller_base_reg = opt_scan_max_reg_plus1(in_code, fn.old_pc, n, max(fn.param_count, fn.old_max_regs));

    // Pass 1: Build old_pc -> expanded_pc map (identical predicate to `opt_measure_inline`).
    ushort old_to_exp[OPT_MAX_FN_INSNS];
    uint cur = 0u;
    uint out_max_regs = caller_base_reg;
    bool peeled_self = false;
    for (uint pc = 0u; pc < n; pc++) {
        old_to_exp[pc] = ushort(cur);
        ulong w = in_code[fn.old_pc + pc];
        bool did_inline = false;
        if (opt_op(w) == OP_CALL) {
            uint cid = opt_find_fn_by_pc(fn_metas, num_fns, as_type<uint>(opt_imm(w)));
            if (cid != 0xFFFFFFFFu) {
                uint body_len = opt_inline_callee_body_len(in_code, fn_metas, fid, cid, pc, n, peeled_self);
                if (body_len > 0u) {
                    OptFnMeta cm = fn_metas[cid];
                    uint argc = opt_c(w);
                    uint callee_regs = opt_scan_max_reg_plus1(in_code, cm.old_pc, cm.old_len, max(cm.param_count, cm.old_max_regs));
                    uint ro_mask = opt_callee_ro_param_mask(in_code, cm.old_pc, cm.old_len, argc);
                    uint site_len = opt_inline_copy_count(argc, ro_mask) + body_len;
                    uint rem_orig = n - pc - 1u;
                    if (argc == cm.param_count &&
                        caller_base_reg + callee_regs <= 240u &&
                        cur + site_len + rem_orig <= OPT_MAX_INLINE_FN_INSNS) {
                        cur += site_len;
                        if (caller_base_reg + callee_regs > out_max_regs) {
                            out_max_regs = caller_base_reg + callee_regs;
                        }
                        did_inline = true;
                        if (cid == fid) peeled_self = true;
                    }
                }
            }
        }
        if (!did_inline) cur += 1u;
    }

    // Pass 2: Emit expanded instructions with remapped branch offsets & CALL targets.
    cur = 0u;
    peeled_self = false;
    ushort callee_map[OPT_MAX_INLINE_ACYCLIC_CALLEE];
    for (uint pc = 0u; pc < n; pc++) {
        ulong w = in_code[fn.old_pc + pc];
        uint op = opt_op(w);
        bool did_inline = false;
        if (op == OP_CALL) {
            uint cid = opt_find_fn_by_pc(fn_metas, num_fns, as_type<uint>(opt_imm(w)));
            if (cid != 0xFFFFFFFFu) {
                uint body_len = opt_inline_callee_body_len(in_code, fn_metas, fid, cid, pc, n, peeled_self);
                if (body_len > 0u) {
                    OptFnMeta cm = fn_metas[cid];
                    uint argc = opt_c(w);
                    uint callee_regs = opt_scan_max_reg_plus1(in_code, cm.old_pc, cm.old_len, max(cm.param_count, cm.old_max_regs));
                    uint ro_mask = opt_callee_ro_param_mask(in_code, cm.old_pc, cm.old_len, argc);
                    uint site_len = opt_inline_copy_count(argc, ro_mask) + body_len;
                    uint rem_orig = n - pc - 1u;
                    if (argc == cm.param_count &&
                        caller_base_reg + callee_regs <= 240u &&
                        cur + site_len + rem_orig <= OPT_MAX_INLINE_FN_INSNS) {
                        uint call_dst = opt_a(w);
                        uint arg_base = opt_b(w);
                        uint reg_off  = caller_base_reg;
                        uint clen     = cm.old_len;
                        uint cbase    = cm.old_pc;
                        uint cm_pos   = 0u;
                        for (uint ci = 0u; ci < clen; ci++) {
                            callee_map[ci] = ushort(cm_pos);
                            uint cop = opt_op(in_code[cbase + ci]);
                            cm_pos += (ci + 1u < clen && cop == OP_RET) ? 2u : 1u;
                        }
                        uint inline_end = cur + site_len;
                        for (uint k = 0u; k < argc; k++) {
                            if (k >= 32u || (ro_mask & (1u << k)) == 0u) {
                                exp_code[out_base + cur++] = encode_insn(OP_MOV, reg_off + k, arg_base + k, 0u, 0);
                            }
                        }
                        uint body_start = cur;
                        for (uint ci = 0u; ci + 1u < clen; ci++) {
                            ulong cw = in_code[cbase + ci];
                            uint cop = opt_op(cw);
                            if (cop == OP_RET) {
                                uint ma = opt_inline_map_reg(opt_a(cw), reg_off, arg_base, argc, ro_mask);
                                exp_code[out_base + cur++] = encode_insn(OP_MOV, call_dst, ma, 0u, 0);
                                exp_code[out_base + cur] = encode_insn(OP_JMP, 0u, 0u, 0u, int(inline_end) - int(cur));
                                cur++;
                            } else if (cop == OP_RET_VOID) {
                                exp_code[out_base + cur] = encode_insn(OP_JMP, 0u, 0u, 0u, int(inline_end) - int(cur));
                                cur++;
                            } else {
                                ulong ow = opt_offset_insn_regs(cw, reg_off, arg_base, argc, ro_mask);
                                if (cop == OP_JMP || cop == OP_JZ || cop == OP_JNZ || cop == OP_CMP_JZ || cop == OP_TBZ) {
                                    int ot = int(ci) + opt_imm(cw);
                                    uint nt = inline_end;
                                    if (ot >= 0 && uint(ot) < clen) {
                                        nt = body_start + uint(callee_map[uint(ot)]);
                                    }
                                    ow = encode_insn(opt_op(ow), opt_a(ow), opt_b(ow), opt_c(ow), int(nt) - int(cur));
                                } else if (cop == OP_CALL) {
                                    ow = (ow & 0xFFFFFFFFUL) | (ulong(exp_pcs[cid]) << 32);
                                }
                                exp_code[out_base + cur++] = ow;
                            }
                        }
                        ulong last_w = in_code[cbase + clen - 1u];
                        if (opt_op(last_w) == OP_RET) {
                            uint ma = opt_inline_map_reg(opt_a(last_w), reg_off, arg_base, argc, ro_mask);
                            exp_code[out_base + cur++] = encode_insn(OP_MOV, call_dst, ma, 0u, 0);
                        } else {
                            exp_code[out_base + cur++] = encode_insn(OP_NOP, 0u, 0u, 0u, 0);
                        }
                        did_inline = true;
                        if (cid == fid) peeled_self = true;
                    }
                }
            }
        }
        if (!did_inline) {
            if (op == OP_JMP || op == OP_JZ || op == OP_JNZ || op == OP_CMP_JZ || op == OP_TBZ) {
                int old_t = int(pc) + opt_imm(w);
                uint new_t = out_len_expected;
                if (old_t >= 0 && uint(old_t) < n) {
                    new_t = uint(old_to_exp[uint(old_t)]);
                }
                int new_rel = int(new_t) - int(cur);
                w = encode_insn(op, opt_a(w), opt_b(w), opt_c(w), new_rel);
            } else if (op == OP_CALL) {
                uint cid = opt_find_fn_by_pc(fn_metas, num_fns, as_type<uint>(opt_imm(w)));
                if (cid != 0xFFFFFFFFu) {
                    w = (w & 0xFFFFFFFFUL) | (ulong(exp_pcs[cid]) << 32);
                }
            }
            exp_code[out_base + cur++] = w;
        }
    }

    OptFnMeta em;
    em.old_pc = out_base;
    em.old_len = cur;
    em.param_count = fn.param_count;
    em.old_max_regs = min(out_max_regs, 256u);
    exp_metas[fid] = em;
}

// Does `word` read virtual register `r`?
