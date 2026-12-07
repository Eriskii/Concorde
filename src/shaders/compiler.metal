// GPU-parallel structural indexing, lock-free symbol table, single-pass function compiler,
// and 1-thread-per-instruction bytecode packer & relocator.

// Stage 2A: Compute brace nesting deltas (+1 for `{`, -1 for `}`, 0 otherwise).
kernel void brace_depth_deltas(
    device const Token* tokens     [[buffer(0)]],
    device uint*        deltas     [[buffer(1)]],
    constant uint&      num_tokens [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_tokens) return;
    uint k = tokens[gid].kind;
    deltas[gid] = (k == TOK_LBRACE) ? 1u : ((k == TOK_RBRACE) ? 0xFFFFFFFFu : 0u);
}

// Stage 2B: Mark top-level `fn` declarations (`brace_depth == 0`).
kernel void mark_top_level_fns(
    device const Token* tokens      [[buffer(0)]],
    device const uint*  brace_depth [[buffer(1)]],
    device uint*        fn_flags    [[buffer(2)]],
    constant uint&      num_tokens  [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_tokens) return;
    fn_flags[gid] = (tokens[gid].kind == TOK_KW_FN && brace_depth[gid] == 0u) ? 1u : 0u;
}

// Stage 2C: Scatter top-level `fn` token indices into dense `fn_start_toks[0..num_fns)`.
kernel void scatter_fn_starts(
    device const uint* fn_flags      [[buffer(0)]],
    device const uint* fn_indices    [[buffer(1)]],
    device uint*       fn_start_toks [[buffer(2)]],
    constant uint&     num_tokens    [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_tokens) return;
    if (fn_flags[gid] != 0u) {
        fn_start_toks[fn_indices[gid]] = gid;
    }
}

// Stage 2D: Parse function signatures in parallel, compute scratch code capacities,
// and populate the lock-free open-addressing GPU symbol table (name_hash -> fn_id).
kernel void extract_fn_headers(
    device const Token*  tokens        [[buffer(0)]],
    device const uint*   brace_depth   [[buffer(1)]],
    device const uint*   fn_start_toks [[buffer(2)]],
    device FnHeader*     headers       [[buffer(3)]],
    device uint*         scratch_caps  [[buffer(4)]],
    device atomic_uint*  sym_hashes    [[buffer(5)]],
    device uint*         sym_fn_ids    [[buffer(6)]],
    constant uint&       num_tokens    [[buffer(7)]],
    constant uint&       num_fns       [[buffer(8)]],
    constant uint&       sym_mask      [[buffer(9)]],
    uint fid [[thread_position_in_grid]]
) {
    if (fid >= num_fns) return;

    uint start = fn_start_toks[fid];
    uint limit = (fid + 1u < num_fns) ? fn_start_toks[fid + 1u] : num_tokens;

    uint name_tok = (start + 1u < limit) ? (start + 1u) : start;
    uint name_hash = (tokens[name_tok].kind == TOK_IDENT) ? tokens[name_tok].data : 0u;

    // Scan parameter list `(...)` and locate opening `{` of function body.
    uint p = name_tok + 1u;
    uint param_count = 0u;
    if (p < limit && tokens[p].kind == TOK_LPAREN) {
        p++;
        uint paren_depth = 1u;
        while (p < limit && paren_depth > 0u) {
            uint k = tokens[p].kind;
            if (k == TOK_LPAREN) paren_depth++;
            else if (k == TOK_RPAREN) paren_depth--;
            else if (k == TOK_COLON && paren_depth == 1u) param_count++;
            p++;
        }
    }

    uint body_tok = limit;
    while (p < limit) {
        if (tokens[p].kind == TOK_LBRACE && brace_depth[p] == 0u) {
            body_tok = p;
            break;
        }
        p++;
    }

    // Find matching closing `}` of the function body (exclusive depth before `}` is 1).
    uint end_tok = limit;
    if (body_tok < limit) {
        for (uint q = body_tok + 1u; q < limit; q++) {
            if (tokens[q].kind == TOK_RBRACE && brace_depth[q] == 1u) {
                end_tok = q + 1u;
                break;
            }
        }
    }

    uint tok_len = (end_tok > start) ? (end_tok - start) : 0u;
    uint cap = tok_len * 3u + 32u;

    FnHeader h;
    h.start_tok = start;
    h.end_tok = end_tok;
    h.body_tok = body_tok;
    h.name_tok = name_tok;
    h.name_hash = name_hash;
    h.param_count = param_count;
    h.scratch_offset = 0u;
    h.scratch_cap = cap;
    headers[fid] = h;
    scratch_caps[fid] = cap;

    // Insert into lock-free GPU hash table.
    if (name_hash != 0u) {
        uint slot = name_hash & sym_mask;
        for (uint probe = 0u; probe <= sym_mask; probe++) {
            uint expected = 0u;
            if (atomic_compare_exchange_weak_explicit(
                    &sym_hashes[slot], &expected, name_hash,
                    memory_order_relaxed, memory_order_relaxed)) {
                sym_fn_ids[slot] = fid;
                break;
            }
            if (expected == name_hash) {
                break;
            }
            slot = (slot + 1u) & sym_mask;
        }
    }
}

// --- Stage 3: Iterative Single-Pass GPU Function Compiler ---

constant uint MAX_LOCALS     = 64;
constant uint MAX_OP_STACK   = 64;
constant uint MAX_VAL_STACK  = 64;
constant uint MAX_CTRL_STACK = 32;
constant uint MAX_PATCHES    = 64;
constant uint MAX_REGS       = 254;

// Shunting-yard operator stack entries
constant uchar OPK_LPAREN = 1;
constant uchar OPK_CALL   = 2;
constant uchar OPK_UNARY  = 3;
constant uchar OPK_BIN    = 4;
constant uchar OPK_AND    = 5; // Short-circuit &&
constant uchar OPK_OR     = 6; // Short-circuit ||

// Control-flow stack frame kinds
constant uchar CTRL_FN    = 0;
constant uchar CTRL_BLOCK = 1;
constant uchar CTRL_IF    = 2;
constant uchar CTRL_ELSE  = 3;
constant uchar CTRL_WHILE = 4;
constant uchar CTRL_LOOP  = 5;

struct OpItem {
    uchar kind;
    uchar prec;
    uchar a;    // opcode (UNARY/BIN), call_dst (CALL), or result_reg (AND/OR)
    uchar b;    // arg_base (CALL)
    uchar c;    // arg_count (CALL)
    uint  aux;  // callee_fn_id (CALL) or jump patch_pc (AND/OR)
};

struct CtrlFrame {
    uchar kind;
    uchar saved_locals;
    uchar is_tail;       // 1 if tail expression should RET
    uchar target_reg;    // 0xFF = none, else MOV tail expr into this reg
    uchar expect_semi;   // 1 if trailing `;` expected after `if` expr closes
    uint  loop_start_pc;
    uint  false_jmp_pc;  // JZ patch for IF / WHILE
};

struct PatchItem {
    uint ctrl_idx;
    uint jmp_pc;
};

struct CompilerState {
    device const Token*    tokens;
    device const uint*     tok_hi32;
    device const FnHeader* headers;
    device const uint*     sym_hashes;
    device const uint*     sym_fn_ids;
    device ulong*          out_code;
    uint sym_mask;
    uint end_tok;
    uint code_base;
    uint code_cap;
    uint pc;
    uint pos;
    uint error_code;
    uint error_tok;

    uint  local_count;
    uint  temp_top;
    uint  max_regs;
    uint  local_hash[MAX_LOCALS];
    uchar local_reg[MAX_LOCALS];
    uchar local_mut[MAX_LOCALS];
};

inline void set_err(thread CompilerState& st, uint code, uint tok) {
    if (st.error_code == ERR_NONE) {
        st.error_code = code;
        st.error_tok = tok;
    }
}

inline void emit(thread CompilerState& st, ulong insn) {
    if (st.error_code != ERR_NONE) return;
    if (st.pc >= st.code_cap) {
        set_err(st, ERR_CODE_OVERFLOW, st.pos);
        return;
    }
    st.out_code[st.code_base + st.pc] = insn;
    st.pc++;
}

inline void patch_jmp(thread CompilerState& st, uint jmp_pc, uint target_pc) {
    if (st.error_code != ERR_NONE) return;
    int rel = int(target_pc) - int(jmp_pc);
    ulong old = st.out_code[st.code_base + jmp_pc];
    st.out_code[st.code_base + jmp_pc] = (old & 0xFFFFFFFFUL) | (ulong(as_type<uint>(rel)) << 32);
}

inline uchar alloc_temp(thread CompilerState& st) {
    if (st.temp_top >= MAX_REGS) {
        set_err(st, ERR_REG_OVERFLOW, st.pos);
        return 0;
    }
    uchar r = uchar(st.temp_top);
    st.temp_top++;
    if (st.temp_top > st.max_regs) st.max_regs = st.temp_top;
    return r;
}

inline int find_local(thread const CompilerState& st, uint hash) {
    for (int i = int(st.local_count) - 1; i >= 0; i--) {
        if (st.local_hash[i] == hash) return i;
    }
    return -1;
}

inline uint sym_lookup(thread const CompilerState& st, uint hash) {
    if (hash == 0u) return 0xFFFFFFFFu;
    uint slot = hash & st.sym_mask;
    for (uint probe = 0u; probe <= st.sym_mask; probe++) {
        uint h = st.sym_hashes[slot];
        if (h == 0u) return 0xFFFFFFFFu;
        if (h == hash) return st.sym_fn_ids[slot];
        slot = (slot + 1u) & st.sym_mask;
    }
    return 0xFFFFFFFFu;
}

inline bool is_assign_op(uint k, thread uint& out_alu_op) {
    switch (k) {
        case TOK_EQ:         out_alu_op = 0u;          return true;
        case TOK_PLUS_EQ:    out_alu_op = OP_ADD;      return true;
        case TOK_MINUS_EQ:   out_alu_op = OP_SUB;      return true;
        case TOK_STAR_EQ:    out_alu_op = OP_MUL;      return true;
        case TOK_SLASH_EQ:   out_alu_op = OP_DIV;      return true;
        case TOK_PERCENT_EQ: out_alu_op = OP_MOD;      return true;
        case TOK_AMP_EQ:     out_alu_op = OP_BIT_AND;  return true;
        case TOK_PIPE_EQ:    out_alu_op = OP_BIT_OR;   return true;
        case TOK_CARET_EQ:   out_alu_op = OP_BIT_XOR;  return true;
        case TOK_SHL_EQ:     out_alu_op = OP_SHL;      return true;
        case TOK_SHR_EQ:     out_alu_op = OP_SHR;      return true;
        default:             out_alu_op = 0u;          return false;
    }
}

inline bool map_binary_op(uint k, thread uchar& out_op, thread uchar& out_prec) {
    switch (k) {
        case TOK_STAR:      out_op = uchar(OP_MUL);     out_prec = 11; return true;
        case TOK_SLASH:     out_op = uchar(OP_DIV);     out_prec = 11; return true;
        case TOK_PERCENT:   out_op = uchar(OP_MOD);     out_prec = 11; return true;
        case TOK_PLUS:      out_op = uchar(OP_ADD);     out_prec = 10; return true;
        case TOK_MINUS:     out_op = uchar(OP_SUB);     out_prec = 10; return true;
        case TOK_SHL:       out_op = uchar(OP_SHL);     out_prec = 9;  return true;
        case TOK_SHR:       out_op = uchar(OP_SHR);     out_prec = 9;  return true;
        case TOK_AMP:       out_op = uchar(OP_BIT_AND); out_prec = 8;  return true;
        case TOK_CARET:     out_op = uchar(OP_BIT_XOR); out_prec = 7;  return true;
        case TOK_PIPE:      out_op = uchar(OP_BIT_OR);  out_prec = 6;  return true;
        case TOK_EQ_EQ:     out_op = uchar(OP_EQ);      out_prec = 5;  return true;
        case TOK_BANG_EQ:   out_op = uchar(OP_NE);      out_prec = 5;  return true;
        case TOK_LT:        out_op = uchar(OP_LT);      out_prec = 5;  return true;
        case TOK_LE:        out_op = uchar(OP_LE);      out_prec = 5;  return true;
        case TOK_GT:        out_op = uchar(OP_GT);      out_prec = 5;  return true;
        case TOK_GE:        out_op = uchar(OP_GE);      out_prec = 5;  return true;
        default: return false;
    }
}

inline void apply_op(
    thread CompilerState& st,
    OpItem item,
    thread uchar* val_stack,
    thread uint& val_top
) {
    if (st.error_code != ERR_NONE) return;

    if (item.kind == OPK_UNARY) {
        if (val_top < 1u) { set_err(st, ERR_SYNTAX, st.pos); return; }
        uchar src = val_stack[val_top - 1u];
        uchar dst = (uint(src) >= st.local_count) ? src : alloc_temp(st);
        emit(st, encode_insn(uint(item.a), uint(dst), uint(src), 0u, 0));
        val_stack[val_top - 1u] = dst;
    } else if (item.kind == OPK_BIN) {
        if (val_top < 2u) { set_err(st, ERR_SYNTAX, st.pos); return; }
        uchar rhs = val_stack[val_top - 1u];
        uchar lhs = val_stack[val_top - 2u];
        val_top--;

        uchar dst;
        if (uint(lhs) >= st.local_count) {
            dst = lhs;
            st.temp_top = uint(lhs) + 1u;
        } else if (uint(rhs) >= st.local_count) {
            dst = rhs;
            st.temp_top = uint(rhs) + 1u;
        } else {
            dst = alloc_temp(st);
        }
        emit(st, encode_insn(uint(item.a), uint(dst), uint(lhs), uint(rhs), 0));
        val_stack[val_top - 1u] = dst;
    } else if (item.kind == OPK_AND || item.kind == OPK_OR) {
        if (val_top < 2u) { set_err(st, ERR_SYNTAX, st.pos); return; }
        uchar rhs = val_stack[val_top - 1u];
        uchar res = item.a;
        val_top--;
        emit(st, encode_insn(OP_BOOL_NORM, uint(res), uint(rhs), 0u, 0));
        patch_jmp(st, item.aux, st.pc);
        st.temp_top = uint(res) + 1u;
        val_stack[val_top - 1u] = res;
    }
}

// Iterative Shunting-Yard expression parser + bytecode emitter.
// Returns the register holding the expression result.
inline uchar parse_expr(thread CompilerState& st, bool stop_at_lbrace) {
    OpItem op_stack[MAX_OP_STACK];
    uchar  val_stack[MAX_VAL_STACK];
    uint op_top = 0u;
    uint val_top = 0u;
    uint paren_depth = 0u;
    bool expect_operand = true;

    while (st.pos < st.end_tok && st.error_code == ERR_NONE) {
        Token tok = st.tokens[st.pos];
        uint k = tok.kind;

        // Expression terminators at outer paren depth 0.
        if (paren_depth == 0u) {
            if (k == TOK_SEMI || k == TOK_RBRACE || k == TOK_COMMA || k == TOK_RPAREN) break;
            if (stop_at_lbrace && k == TOK_LBRACE) break;
        }

        if (expect_operand) {
            if (k == TOK_INT) {
                uchar dst = alloc_temp(st);
                uint lo = tok.data;
                uint hi = st.tok_hi32[st.pos];
                int lo_s = as_type<int>(lo);
                emit(st, encode_insn(OP_LOAD_IMM, uint(dst), 0u, 0u, lo_s));
                // Need LOAD_HI32 if value is not representable by sign-extending lo_s.
                uint expected_hi = (lo_s < 0) ? 0xFFFFFFFFu : 0u;
                if (hi != expected_hi) {
                    emit(st, encode_insn(OP_LOAD_HI32, uint(dst), 0u, 0u, as_type<int>(hi)));
                }
                if (val_top >= MAX_VAL_STACK) { set_err(st, ERR_STACK_OVERFLOW, st.pos); return 0; }
                val_stack[val_top++] = dst;
                st.pos++;
                expect_operand = false;
            } else if (k == TOK_KW_TRUE || k == TOK_KW_FALSE) {
                uchar dst = alloc_temp(st);
                emit(st, encode_insn(OP_LOAD_IMM, uint(dst), 0u, 0u, (k == TOK_KW_TRUE) ? 1 : 0));
                if (val_top >= MAX_VAL_STACK) { set_err(st, ERR_STACK_OVERFLOW, st.pos); return 0; }
                val_stack[val_top++] = dst;
                st.pos++;
                expect_operand = false;
            } else if (k == TOK_IDENT) {
                bool is_call = (st.pos + 1u < st.end_tok) && (st.tokens[st.pos + 1u].kind == TOK_LPAREN);
                if (is_call) {
                    uint callee_id = sym_lookup(st, tok.data);
                    if (callee_id == 0xFFFFFFFFu) {
                        set_err(st, ERR_UNKNOWN_FN, st.pos);
                        return 0;
                    }
                    uchar call_dst = alloc_temp(st);
                    uchar arg_base = uchar(st.temp_top);
                    st.pos += 2u; // consume ident + `(`
                    // Zero-argument call fast path: `foo()`
                    if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_RPAREN) {
                        if (st.headers[callee_id].param_count != 0u) {
                            set_err(st, ERR_ARITY_MISMATCH, st.pos);
                            return 0;
                        }
                        emit(st, encode_insn(OP_CALL, uint(call_dst), uint(arg_base), 0u, int(callee_id)));
                        st.temp_top = uint(call_dst) + 1u;
                        if (val_top >= MAX_VAL_STACK) { set_err(st, ERR_STACK_OVERFLOW, st.pos); return 0; }
                        val_stack[val_top++] = call_dst;
                        st.pos++; // consume `)`
                        expect_operand = false;
                    } else {
                        if (op_top >= MAX_OP_STACK) { set_err(st, ERR_STACK_OVERFLOW, st.pos); return 0; }
                        op_stack[op_top++] = OpItem{OPK_CALL, 0, call_dst, arg_base, 0, callee_id};
                        paren_depth++;
                        expect_operand = true;
                    }
                } else {
                    int idx = find_local(st, tok.data);
                    if (idx < 0) {
                        set_err(st, ERR_UNKNOWN_VAR, st.pos);
                        return 0;
                    }
                    if (val_top >= MAX_VAL_STACK) { set_err(st, ERR_STACK_OVERFLOW, st.pos); return 0; }
                    val_stack[val_top++] = st.local_reg[idx];
                    st.pos++;
                    expect_operand = false;
                }
            } else if (k == TOK_LPAREN) {
                if (op_top >= MAX_OP_STACK) { set_err(st, ERR_STACK_OVERFLOW, st.pos); return 0; }
                op_stack[op_top++] = OpItem{OPK_LPAREN, 0, 0, 0, 0, 0u};
                paren_depth++;
                st.pos++;
                expect_operand = true;
            } else if (k == TOK_MINUS || k == TOK_BANG) {
                if (op_top >= MAX_OP_STACK) { set_err(st, ERR_STACK_OVERFLOW, st.pos); return 0; }
                uchar uop = (k == TOK_MINUS) ? uchar(OP_NEG) : uchar(OP_NOT);
                op_stack[op_top++] = OpItem{OPK_UNARY, 12, uop, 0, 0, 0u};
                st.pos++;
                expect_operand = true;
            } else if (k == TOK_PLUS) {
                st.pos++;
                expect_operand = true;
            } else {
                set_err(st, ERR_SYNTAX, st.pos);
                return 0;
            }
        } else {
            // Expecting an infix operator, `,`, or `)`.
            if (k == TOK_COMMA) {
                if (paren_depth == 0u) break;
                while (op_top > 0u && op_stack[op_top - 1u].kind != OPK_CALL && op_stack[op_top - 1u].kind != OPK_LPAREN) {
                    apply_op(st, op_stack[--op_top], val_stack, val_top);
                }
                if (op_top == 0u || op_stack[op_top - 1u].kind != OPK_CALL) {
                    set_err(st, ERR_SYNTAX, st.pos);
                    return 0;
                }
                if (val_top < 1u) { set_err(st, ERR_SYNTAX, st.pos); return 0; }
                uchar arg_reg = val_stack[--val_top];
                uchar slot_reg = op_stack[op_top - 1u].b + op_stack[op_top - 1u].c;
                if (uint(slot_reg) >= MAX_REGS) { set_err(st, ERR_REG_OVERFLOW, st.pos); return 0; }
                if (arg_reg != slot_reg) {
                    emit(st, encode_insn(OP_MOV, uint(slot_reg), uint(arg_reg), 0u, 0));
                }
                op_stack[op_top - 1u].c++;
                st.temp_top = uint(slot_reg) + 1u;
                if (st.temp_top > st.max_regs) st.max_regs = st.temp_top;
                st.pos++;
                // Allow trailing comma before `)` in function calls.
                if (st.pos < st.end_tok && st.tokens[st.pos].kind == TOK_RPAREN) {
                    OpItem call = op_stack[--op_top];
                    paren_depth--;
                    if (uint(call.c) != st.headers[call.aux].param_count) {
                        set_err(st, ERR_ARITY_MISMATCH, st.pos);
                        return 0;
                    }
                    emit(st, encode_insn(OP_CALL, uint(call.a), uint(call.b), uint(call.c), int(call.aux)));
                    st.temp_top = uint(call.a) + 1u;
                    val_stack[val_top++] = call.a;
                    st.pos++;
                    expect_operand = false;
                } else {
                    expect_operand = true;
                }
            } else if (k == TOK_RPAREN) {
                if (paren_depth == 0u) break;
                while (op_top > 0u && op_stack[op_top - 1u].kind != OPK_LPAREN && op_stack[op_top - 1u].kind != OPK_CALL) {
                    apply_op(st, op_stack[--op_top], val_stack, val_top);
                }
                if (op_top == 0u) { set_err(st, ERR_SYNTAX, st.pos); return 0; }
                OpItem top = op_stack[--op_top];
                paren_depth--;
                if (top.kind == OPK_CALL) {
                    if (val_top < 1u) { set_err(st, ERR_SYNTAX, st.pos); return 0; }
                    uchar arg_reg = val_stack[--val_top];
                    uchar slot_reg = top.b + top.c;
                    if (uint(slot_reg) >= MAX_REGS) { set_err(st, ERR_REG_OVERFLOW, st.pos); return 0; }
                    if (arg_reg != slot_reg) {
                        emit(st, encode_insn(OP_MOV, uint(slot_reg), uint(arg_reg), 0u, 0));
                    }
                    top.c++;
                    uint need_regs = uint(slot_reg) + 1u;
                    if (need_regs > st.max_regs) st.max_regs = need_regs;
                    if (uint(top.c) != st.headers[top.aux].param_count) {
                        set_err(st, ERR_ARITY_MISMATCH, st.pos);
                        return 0;
                    }
                    emit(st, encode_insn(OP_CALL, uint(top.a), uint(top.b), uint(top.c), int(top.aux)));
                    st.temp_top = uint(top.a) + 1u;
                    val_stack[val_top++] = top.a;
                }
                st.pos++;
                expect_operand = false;
            } else if (k == TOK_AMP_AMP || k == TOK_PIPE_PIPE) {
                uchar prec = (k == TOK_AMP_AMP) ? 4 : 3;
                while (op_top > 0u && op_stack[op_top - 1u].prec >= prec) {
                    apply_op(st, op_stack[--op_top], val_stack, val_top);
                }
                if (val_top < 1u) { set_err(st, ERR_SYNTAX, st.pos); return 0; }
                uchar lhs = val_stack[val_top - 1u];
                uchar r_res = (uint(lhs) >= st.local_count) ? lhs : alloc_temp(st);
                emit(st, encode_insn(OP_BOOL_NORM, uint(r_res), uint(lhs), 0u, 0));
                val_stack[val_top - 1u] = r_res;
                uint jmp_pc = st.pc;
                uint jmp_op = (k == TOK_AMP_AMP) ? OP_JZ : OP_JNZ;
                emit(st, encode_insn(jmp_op, uint(r_res), 0u, 0u, 0));
                if (op_top >= MAX_OP_STACK) { set_err(st, ERR_STACK_OVERFLOW, st.pos); return 0; }
                uchar kind = (k == TOK_AMP_AMP) ? OPK_AND : OPK_OR;
                op_stack[op_top++] = OpItem{kind, prec, r_res, 0, 0, jmp_pc};
                st.pos++;
                expect_operand = true;
            } else {
                uchar bop = 0;
                uchar bprec = 0;
                if (map_binary_op(k, bop, bprec)) {
                    while (op_top > 0u && op_stack[op_top - 1u].prec >= bprec) {
                        apply_op(st, op_stack[--op_top], val_stack, val_top);
                    }
                    if (op_top >= MAX_OP_STACK) { set_err(st, ERR_STACK_OVERFLOW, st.pos); return 0; }
                    op_stack[op_top++] = OpItem{OPK_BIN, bprec, bop, 0, 0, 0u};
                    st.pos++;
                    expect_operand = true;
                } else {
                    break;
                }
            }
        }
    }

    if (st.error_code != ERR_NONE) return 0;
    if (paren_depth != 0u || expect_operand) {
        set_err(st, ERR_SYNTAX, st.pos);
        return 0;
    }

    while (op_top > 0u) {
        apply_op(st, op_stack[--op_top], val_stack, val_top);
    }

    if (val_top != 1u) {
        set_err(st, ERR_SYNTAX, st.pos);
        return 0;
    }
    return val_stack[0];
}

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
