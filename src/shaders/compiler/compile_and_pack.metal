// Stage 3A: Compile all functions in parallel (1 GPU thread per function).
kernel void compile_functions(
    device const Token*    tokens          [[buffer(0)]],
    device const uint*     tok_hi32        [[buffer(1)]],
    device const FnHeader* headers         [[buffer(2)]],
    device const uint*     scratch_offsets [[buffer(3)]],
    device const uint*     sym_hashes      [[buffer(4)]],
    device const uint*     sym_fn_ids      [[buffer(5)]],
    device ulong*          scratch_code    [[buffer(6)]],
    device FnCompileResult* results        [[buffer(7)]],
    constant uint&         num_fns         [[buffer(8)]],
    constant uint&         sym_mask        [[buffer(9)]],
    uint fid [[thread_position_in_grid]]
) {
    if (fid >= num_fns) return;

    FnHeader hdr = headers[fid];

    CompilerState st;
    st.tokens = tokens;
    st.tok_hi32 = tok_hi32;
    st.headers = headers;
    st.sym_hashes = sym_hashes;
    st.sym_fn_ids = sym_fn_ids;
    st.out_code = scratch_code;
    st.sym_mask = sym_mask;
    st.end_tok = hdr.end_tok;
    st.code_base = scratch_offsets[fid];
    st.code_cap = hdr.scratch_cap;
    st.pc = 0u;
    st.pos = hdr.start_tok;
    st.error_code = ERR_NONE;
    st.error_tok = 0u;
    st.local_count = 0u;
    st.temp_top = 0u;
    st.max_regs = 0u;

    if (hdr.body_tok >= hdr.end_tok) {
        set_err(st, ERR_SYNTAX, hdr.start_tok);
    }

    // Bind function parameters into locals r0..r(param_count-1).
    if (st.error_code == ERR_NONE) {
        uint p = hdr.name_tok + 1u;
        if (p < hdr.body_tok && tokens[p].kind == TOK_LPAREN) {
            p++;
            while (p < hdr.body_tok && tokens[p].kind != TOK_RPAREN) {
                uchar is_mut = 0;
                if (tokens[p].kind == TOK_KW_MUT) {
                    is_mut = 1;
                    p++;
                }
                if (p < hdr.body_tok && tokens[p].kind == TOK_IDENT) {
                    if (st.local_count >= MAX_LOCALS) {
                        set_err(st, ERR_STACK_OVERFLOW, p);
                        break;
                    }
                    uint li = st.local_count++;
                    st.local_hash[li] = tokens[p].data;
                    st.local_reg[li] = uchar(li);
                    st.local_mut[li] = is_mut;
                    p++;
                    // Skip `: Type` until `,` or `)`
                    while (p < hdr.body_tok && tokens[p].kind != TOK_COMMA && tokens[p].kind != TOK_RPAREN) {
                        p++;
                    }
                }
                if (p < hdr.body_tok && tokens[p].kind == TOK_COMMA) p++;
                else if (p < hdr.body_tok && tokens[p].kind != TOK_RPAREN) p++;
            }
        }
        st.temp_top = st.local_count;
        st.max_regs = st.local_count;
        st.pos = hdr.body_tok + 1u; // first token inside `{ ... }`
    }

    CtrlFrame ctrl_stack[MAX_CTRL_STACK];
    PatchItem break_patches[MAX_PATCHES];
    PatchItem if_end_patches[MAX_PATCHES];
    uint ctrl_top = 0u;
    uint break_top = 0u;
    uint if_end_top = 0u;

    if (st.error_code == ERR_NONE) {
        ctrl_stack[ctrl_top++] = CtrlFrame{CTRL_FN, uchar(st.local_count), 1, 0xFF, 0, 0u, 0u};
    }

    // Main iterative statement/block loop.
    while (ctrl_top > 0u && st.pos < st.end_tok && st.error_code == ERR_NONE) {
        st.temp_top = st.local_count;
        Token tok = tokens[st.pos];
        uint k = tok.kind;

        if (k == TOK_SEMI) {
            st.pos++;
            continue;
        }

        // Closing brace `}`: finish top control-flow frame.
        if (k == TOK_RBRACE) {
            st.pos++;
            uint cur_idx = ctrl_top - 1u;
            CtrlFrame frame = ctrl_stack[cur_idx];
            st.local_count = uint(frame.saved_locals);
            st.temp_top = st.local_count;

            if (frame.kind == CTRL_FN) {
                ctrl_top--;
                // Emit implicit RET_VOID if function didn't end with RET.
                bool ends_with_ret = (st.pc > 0u) && (
                    ((scratch_code[st.code_base + st.pc - 1u] & 0xFFUL) == OP_RET) ||
                    ((scratch_code[st.code_base + st.pc - 1u] & 0xFFUL) == OP_RET_VOID)
                );
                if (!ends_with_ret) {
                    emit(st, encode_insn(OP_RET_VOID, 0u, 0u, 0u, 0));
                }
            } else if (frame.kind == CTRL_BLOCK) {
                ctrl_top--;
            } else if (frame.kind == CTRL_WHILE || frame.kind == CTRL_LOOP) {
                int back_rel = int(frame.loop_start_pc) - int(st.pc);
                emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, back_rel));
                if (frame.kind == CTRL_WHILE) {
                    patch_jmp(st, frame.false_jmp_pc, st.pc);
                }
                // Patch and remove all `break` jumps targeting `cur_idx`.
                uint write_i = 0u;
                for (uint bi = 0u; bi < break_top; bi++) {
                    if (break_patches[bi].ctrl_idx == cur_idx) {
                        patch_jmp(st, break_patches[bi].jmp_pc, st.pc);
                    } else {
                        break_patches[write_i++] = break_patches[bi];
                    }
                }
                break_top = write_i;
                ctrl_top--;
            } else if (frame.kind == CTRL_IF) {
                if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_ELSE) {
                    // Jump over remaining else/else-if chain.
                    if (if_end_top >= MAX_PATCHES) { set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                    if_end_patches[if_end_top++] = PatchItem{cur_idx, st.pc};
                    emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));
                    patch_jmp(st, frame.false_jmp_pc, st.pc);
                    st.pos++; // consume `else`

                    if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_IF) {
                        st.pos++; // consume `if`
                        uchar cond_reg = parse_expr(st, true);
                        if (st.error_code != ERR_NONE) break;
                        uint new_false = st.pc;
                        emit(st, encode_insn(OP_JZ, uint(cond_reg), 0u, 0u, 0));
                        if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_LBRACE) {
                            set_err(st, ERR_SYNTAX, st.pos);
                            break;
                        }
                        st.pos++; // consume `{`
                        ctrl_stack[cur_idx].false_jmp_pc = new_false;
                        ctrl_stack[cur_idx].saved_locals = uchar(st.local_count);
                    } else {
                        if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_LBRACE) {
                            set_err(st, ERR_SYNTAX, st.pos);
                            break;
                        }
                        st.pos++; // consume `{`
                        ctrl_stack[cur_idx].kind = CTRL_ELSE;
                        ctrl_stack[cur_idx].saved_locals = uchar(st.local_count);
                    }
                } else {
                    patch_jmp(st, frame.false_jmp_pc, st.pc);
                    uint write_i = 0u;
                    for (uint ei = 0u; ei < if_end_top; ei++) {
                        if (if_end_patches[ei].ctrl_idx == cur_idx) {
                            patch_jmp(st, if_end_patches[ei].jmp_pc, st.pc);
                        } else {
                            if_end_patches[write_i++] = if_end_patches[ei];
                        }
                    }
                    if_end_top = write_i;
                    ctrl_top--;
                    if (frame.expect_semi != 0 && st.pos < st.end_tok && tokens[st.pos].kind == TOK_SEMI) {
                        st.pos++;
                    }
                }
            } else if (frame.kind == CTRL_ELSE) {
                uint write_i = 0u;
                for (uint ei = 0u; ei < if_end_top; ei++) {
                    if (if_end_patches[ei].ctrl_idx == cur_idx) {
                        patch_jmp(st, if_end_patches[ei].jmp_pc, st.pc);
                    } else {
                        if_end_patches[write_i++] = if_end_patches[ei];
                    }
                }
                if_end_top = write_i;
                ctrl_top--;
                if (frame.expect_semi != 0 && st.pos < st.end_tok && tokens[st.pos].kind == TOK_SEMI) {
                    st.pos++;
                }
            }
            continue;
        }

        // `let [mut] name [: Type] = expr;` (supports `let x = if ... { ... } else { ... };`)
        if (k == TOK_KW_LET) {
            st.pos++;
            uchar is_mut = 0;
            if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_MUT) {
                is_mut = 1;
                st.pos++;
            }
            if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_IDENT) {
                set_err(st, ERR_SYNTAX, st.pos);
                break;
            }
            uint var_hash = tokens[st.pos].data;
            st.pos++;
            // Optional `: Type`
            if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_COLON) {
                st.pos++;
                while (st.pos < st.end_tok && tokens[st.pos].kind != TOK_EQ && tokens[st.pos].kind != TOK_SEMI) {
                    st.pos++;
                }
            }
            if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_EQ) {
                set_err(st, ERR_SYNTAX, st.pos);
                break;
            }
            st.pos++; // consume `=`

            if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_KW_IF) {
                // `let x = if cond { ... } else { ... };`
                if (st.local_count >= MAX_LOCALS || ctrl_top >= MAX_CTRL_STACK) {
                    set_err(st, ERR_STACK_OVERFLOW, st.pos);
                    break;
                }
                uint li = st.local_count++;
                st.local_hash[li] = var_hash;
                st.local_reg[li] = uchar(li);
                st.local_mut[li] = is_mut;
                st.temp_top = st.local_count;
                if (st.temp_top > st.max_regs) st.max_regs = st.temp_top;

                st.pos++; // consume `if`
                uchar cond_reg = parse_expr(st, true);
                if (st.error_code != ERR_NONE) break;
                uint false_jmp = st.pc;
                emit(st, encode_insn(OP_JZ, uint(cond_reg), 0u, 0u, 0));
                if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_LBRACE) {
                    set_err(st, ERR_SYNTAX, st.pos);
                    break;
                }
                st.pos++; // consume `{`
                ctrl_stack[ctrl_top++] = CtrlFrame{CTRL_IF, uchar(st.local_count), 0, uchar(li), 1, 0u, false_jmp};
                continue;
            }

            uchar rhs_reg = parse_expr(st, false);
            if (st.error_code != ERR_NONE) break;
            if (st.local_count >= MAX_LOCALS) { set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
            uint li = st.local_count++;
            uchar lreg = uchar(li);
            st.local_hash[li] = var_hash;
            st.local_reg[li] = lreg;
            st.local_mut[li] = is_mut;
            if (st.local_count > st.max_regs) st.max_regs = st.local_count;
            if (rhs_reg != lreg) {
                emit(st, encode_insn(OP_MOV, uint(lreg), uint(rhs_reg), 0u, 0));
            }
            if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_SEMI) st.pos++;
            continue;
        }

        // `return [expr];`
        if (k == TOK_KW_RETURN) {
            st.pos++;
            if (st.pos < st.end_tok && (tokens[st.pos].kind == TOK_SEMI || tokens[st.pos].kind == TOK_RBRACE)) {
                emit(st, encode_insn(OP_RET_VOID, 0u, 0u, 0u, 0));
                if (tokens[st.pos].kind == TOK_SEMI) st.pos++;
            } else {
                uchar r = parse_expr(st, false);
                if (st.error_code != ERR_NONE) break;
                emit(st, encode_insn(OP_RET, uint(r), 0u, 0u, 0));
                if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_SEMI) st.pos++;
            }
            continue;
        }

        // `if cond { ... }`
        if (k == TOK_KW_IF) {
            st.pos++;
            uchar cond_reg = parse_expr(st, true);
            if (st.error_code != ERR_NONE) break;
            uint false_jmp = st.pc;
            emit(st, encode_insn(OP_JZ, uint(cond_reg), 0u, 0u, 0));
            if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_LBRACE) {
                set_err(st, ERR_SYNTAX, st.pos);
                break;
            }
            st.pos++; // consume `{`
            if (ctrl_top >= MAX_CTRL_STACK) { set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
            CtrlFrame parent = ctrl_stack[ctrl_top - 1u];
            ctrl_stack[ctrl_top++] = CtrlFrame{
                CTRL_IF, uchar(st.local_count), parent.is_tail, parent.target_reg, 0, 0u, false_jmp
            };
            continue;
        }

        // `while cond { ... }`
        if (k == TOK_KW_WHILE) {
            st.pos++;
            uint loop_start = st.pc;
            uchar cond_reg = parse_expr(st, true);
            if (st.error_code != ERR_NONE) break;
            uint exit_jmp = st.pc;
            emit(st, encode_insn(OP_JZ, uint(cond_reg), 0u, 0u, 0));
            if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_LBRACE) {
                set_err(st, ERR_SYNTAX, st.pos);
                break;
            }
            st.pos++; // consume `{`
            if (ctrl_top >= MAX_CTRL_STACK) { set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
            ctrl_stack[ctrl_top++] = CtrlFrame{CTRL_WHILE, uchar(st.local_count), 0, 0xFF, 0, loop_start, exit_jmp};
            continue;
        }

        // `loop { ... }`
        if (k == TOK_KW_LOOP) {
            st.pos++;
            if (st.pos >= st.end_tok || tokens[st.pos].kind != TOK_LBRACE) {
                set_err(st, ERR_SYNTAX, st.pos);
                break;
            }
            st.pos++; // consume `{`
            if (ctrl_top >= MAX_CTRL_STACK) { set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
            ctrl_stack[ctrl_top++] = CtrlFrame{CTRL_LOOP, uchar(st.local_count), 0, 0xFF, 0, st.pc, 0u};
            continue;
        }

        // `break;` / `continue;`
        if (k == TOK_KW_BREAK || k == TOK_KW_CONTINUE) {
            int loop_idx = -1;
            for (int ci = int(ctrl_top) - 1; ci >= 0; ci--) {
                uchar ck = ctrl_stack[ci].kind;
                if (ck == CTRL_WHILE || ck == CTRL_LOOP) {
                    loop_idx = ci;
                    break;
                }
            }
            if (loop_idx < 0) {
                set_err(st, ERR_BREAK_OUTSIDE_LOOP, st.pos);
                break;
            }
            if (k == TOK_KW_BREAK) {
                if (break_top >= MAX_PATCHES) { set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
                break_patches[break_top++] = PatchItem{uint(loop_idx), st.pc};
                emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, 0));
            } else {
                int rel = int(ctrl_stack[loop_idx].loop_start_pc) - int(st.pc);
                emit(st, encode_insn(OP_JMP, 0u, 0u, 0u, rel));
            }
            st.pos++;
            if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_SEMI) st.pos++;
            continue;
        }

        // Bare nested block `{ ... }`
        if (k == TOK_LBRACE) {
            st.pos++;
            if (ctrl_top >= MAX_CTRL_STACK) { set_err(st, ERR_STACK_OVERFLOW, st.pos); break; }
            ctrl_stack[ctrl_top++] = CtrlFrame{CTRL_BLOCK, uchar(st.local_count), 0, 0xFF, 0, 0u, 0u};
            continue;
        }

        // Assignment statement: `ident (= | += | -= | ...) expr;`
        if (k == TOK_IDENT && st.pos + 1u < st.end_tok) {
            uint alu_op = 0u;
            if (is_assign_op(tokens[st.pos + 1u].kind, alu_op)) {
                int li = find_local(st, tok.data);
                if (li < 0) { set_err(st, ERR_UNKNOWN_VAR, st.pos); break; }
                if (st.local_mut[li] == 0) { set_err(st, ERR_IMMUTABLE_ASSIGN, st.pos); break; }
                uchar lreg = st.local_reg[li];
                st.pos += 2u; // consume ident + assign op
                uchar rhs = parse_expr(st, false);
                if (st.error_code != ERR_NONE) break;
                if (alu_op == 0u) {
                    if (rhs != lreg) emit(st, encode_insn(OP_MOV, uint(lreg), uint(rhs), 0u, 0));
                } else {
                    emit(st, encode_insn(alu_op, uint(lreg), uint(lreg), uint(rhs), 0));
                }
                if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_SEMI) st.pos++;
                continue;
            }
        }

        // Expression statement (`expr;`) or tail expression (`expr` right before `}`).
        uchar expr_reg = parse_expr(st, false);
        if (st.error_code != ERR_NONE) break;

        if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_SEMI) {
            st.pos++;
        } else if (st.pos < st.end_tok && tokens[st.pos].kind == TOK_RBRACE) {
            CtrlFrame frame = ctrl_stack[ctrl_top - 1u];
            if (frame.target_reg != 0xFF) {
                if (expr_reg != frame.target_reg) {
                    emit(st, encode_insn(OP_MOV, uint(frame.target_reg), uint(expr_reg), 0u, 0));
                }
            } else if (frame.is_tail != 0) {
                emit(st, encode_insn(OP_RET, uint(expr_reg), 0u, 0u, 0));
            }
        } else {
            set_err(st, ERR_SYNTAX, st.pos);
            break;
        }
    }

    FnCompileResult res;
    res.code_len = (st.error_code == ERR_NONE) ? st.pc : 0u;
    res.max_regs = st.max_regs;
    res.error_code = st.error_code;
    res.error_tok = st.error_tok;
    results[fid] = res;
}

// Helper kernel to extract `code_len` array from `FnCompileResult` for GPU exclusive scan.
kernel void extract_code_lens(
    device const FnCompileResult* results   [[buffer(0)]],
    device uint*                  code_lens [[buffer(1)]],
    constant uint&                num_fns   [[buffer(2)]],
    uint fid [[thread_position_in_grid]]
) {
    if (fid >= num_fns) return;
    code_lens[fid] = results[fid].code_len;
}

// Stage 4: Compact scratch bytecode into dense final binary & relocate all OP_CALL targets.
// Runs 1 GPU thread per final instruction across the entire program (perfect load balance).
kernel void pack_and_relocate(
    device const uint*  fn_code_offsets [[buffer(0)]],
    device const uint*  scratch_offsets [[buffer(1)]],
    device const ulong* scratch_code    [[buffer(2)]],
    device ulong*       final_code      [[buffer(3)]],
    constant uint&      num_fns         [[buffer(4)]],
    constant uint&      total_insns     [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total_insns) return;

    // Upper-bound binary search: find last `f` where fn_code_offsets[f] <= gid.
    uint lo = 0u;
    uint hi = num_fns;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1;
        if (fn_code_offsets[mid] <= gid) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    uint f = lo - 1u;
    uint local_pc = gid - fn_code_offsets[f];
    ulong insn = scratch_code[scratch_offsets[f] + local_pc];

    // Relocate OP_CALL directly from callee fn_id to final relocated PC (zero linker!).
    if ((insn & 0xFFUL) == OP_CALL) {
        uint callee_id = uint(insn >> 32);
        uint callee_pc = fn_code_offsets[callee_id];
        insn = (insn & 0xFFFFFFFFUL) | (ulong(callee_pc) << 32);
    }

    final_code[gid] = insn;
}
