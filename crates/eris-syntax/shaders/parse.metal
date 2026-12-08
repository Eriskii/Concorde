// The parser machine: one thread per unit runs a bytecode program (see isa.rs) with an explicit stack in device
// memory. Nodes go to a chunked record pool in creation order; their final pre-order position is (scan of per-token
// node counts)[start token] + j, computed after all units finished (syn_relocate).

struct ParseParams {
    uint n_tokens; uint unit_cap; uint pool_cap; uint stack_words;
    uint split_min; uint level; uint prog_len; uint sets_len;
    uint jt_len; uint split_big; uint chunk; uint pad2;
    uint entry_pc[8];
};

// The program, class sets and jump tables are copied into threadgroup memory once per threadgroup: every machine
// instruction would otherwise pay a dependent device-memory load for its own fetch and set test.
#define PROG_MAX 1536
#define SETS_MAX 128
#define JT_MAX 32

inline uint cls_at(device const uchar* cls, uint p, uint end) { return p < end ? uint(cls[p]) : C_EOF; }
inline uint glue(uint c) { return (c < C_COLONCOLON || c > C_ELLIPSIS) ? 1u : (c >= C_DOTDOTEQ ? 3u : 2u); }
inline bool in_set(threadgroup const uint* sets, uint s, uint c) { return ((sets[(s << 2) + (c >> 5)] >> (c & 31u)) & 1u) != 0u; }
inline bool is_open_c(uint c) { return c == C_LPAREN || c == C_LBRACK || c == C_LBRACE; }
inline bool is_close_c(uint c) { return c == C_RPAREN || c == C_RBRACK || c == C_RBRACE; }

// Position after the matching `>` of the `<` at p (generic argument lists contain no unbalanced `>` apart from the
// `>` of `->`, which the classifier folded into a glued terminal). Returns p of the stopper on failure.
inline uint skip_angles(device const uchar* cls, device const uint* tm, uint p, uint end) {
    uint depth = 0;
    for (;;) {
        uint c = cls_at(cls, p, end);
        if (c == C_EOF || c == C_SEMI || is_close_c(c)) return p;
        if (c == C_LT) depth++;
        else if (c == C_GT) { depth--; if (depth == 0) return p + 1; }
        else if (is_open_c(c)) p = tm[p];
        p += glue(c);
    }
}

// End of a path starting at p: [`::`] seg (`::` seg | `::<..>`)* or a qualified `<..>::seg...`.
inline uint path_end(device const uchar* cls, device const uint* tm, threadgroup const uint* sets, uint p, uint end) {
    uint c = cls_at(cls, p, end);
    if (c == C_LT) { p = skip_angles(cls, tm, p, end); if (cls_at(cls, p, end) != C_COLONCOLON) return p; p += 2; }
    else if (c == C_COLONCOLON) p += 2;
    for (;;) {
        if (!in_set(sets, SETID_PATHSEG, cls_at(cls, p, end))) return p;
        p++;
        if (cls_at(cls, p, end) != C_COLONCOLON) return p;
        uint c2 = cls_at(cls, p + 2, end);
        if (c2 == C_LT) {
            p = skip_angles(cls, tm, p + 2, end);
            if (cls_at(cls, p, end) == C_COLONCOLON) { p += 2; continue; }
            return p;
        }
        if (!in_set(sets, SETID_PATHSEG, c2)) return p;
        p += 2;
    }
}

inline bool lookahead(uint sub, uint setid, device const uchar* cls, device const uint* tm, threadgroup const uint* sets,
                      uint pos, uint end) {
    uint c0 = cls_at(cls, pos, end);
    switch (sub) {
        case X_AFTER_PATH: return in_set(sets, setid, cls_at(cls, path_end(cls, tm, sets, pos, end), end));
        case X_RANGE: {
            uint p = pos;
            uint c = c0;
            if (c == C_MINUS) { p++; c = cls_at(cls, p, end); }
            if (c >= C_LIT_INT && c <= C_LIT_OTHER) p++;
            else if (c == C_LT || in_set(sets, SETID_PATHSEG, c)) {
                uint q = path_end(cls, tm, sets, p, end);
                if (q == p) return false;
                p = q;
            } else return false;
            return in_set(sets, SETID_RANGE_OPS, cls_at(cls, p, end));
        }
        case X_PIPE: {
            for (uint p = pos; p < end;) {
                uint c = cls[p];
                if (c == C_PIPE) return true;
                if (c == C_COMMA || c == C_EQ || c == C_FATARROW || c == C_KW_IF) return false;
                if (is_open_c(c)) p = tm[p];
                p += glue(c);
            }
            return false;
        }
        case X_ASSOC: {
            uint p = pos + 1;
            uint c = cls_at(cls, p, end);
            if (c == C_LT) { p = skip_angles(cls, tm, p, end); c = cls_at(cls, p, end); }
            return c == C_EQ || c == C_COLON;
        }
        case X_SELF_PARAM: {
            uint p = pos;
            if (c0 == C_AMP) {
                p++;
                if (cls_at(cls, p, end) == C_LIFETIME) p++;
                if (cls_at(cls, p, end) == C_KW_MUT) p++;
            } else if (c0 == C_KW_MUT) p++;
            if (cls_at(cls, p, end) != C_KW_SELF_LOWER) return false;
            uint c = cls_at(cls, p + 1, end);
            return c == C_COMMA || c == C_COLON || c == C_EOF;
        }
        case X_VIS_PAREN: {
            if (cls_at(cls, pos + 1, end) != C_LPAREN) return false;
            uint m = tm[pos + 1];
            uint c1 = cls_at(cls, pos + 2, end);
            if (c1 == C_KW_IN) return true;
            return m == pos + 3 && (c1 == C_KW_CRATE || c1 == C_KW_SELF_LOWER || c1 == C_KW_SUPER);
        }
        case X_AFTER_FOR: {
            if (cls_at(cls, pos + 1, end) != C_LT) return false;
            return in_set(sets, setid, cls_at(cls, skip_angles(cls, tm, pos + 1, end), end));
        }
        default: return false;
    }
}

inline bool alloc_rec(thread uint& cbase, thread uint& cleft, device atomic_uint* ctl, constant ParseParams& P,
                      thread uint& rec) {
    if (cleft == 0) {
        uint ch = atomic_fetch_add_explicit(&ctl[CTL_CHUNK], 1u, memory_order_relaxed);
        if ((ch + 1u) * CHUNK > P.pool_cap) return false;
        cbase = ch * CHUNK; cleft = CHUNK;
    }
    rec = cbase++; cleft--;
    return true;
}

#define FAIL(code) { fail = (code); fail_pos = pos; halt = true; break; }

kernel void syn_parse(
    device const uchar* cls     [[buffer(0)]],
    device const uint*  aux     [[buffer(1)]],
    device const uint*  tm      [[buffer(2)]],
    device const uint2* prog    [[buffer(3)]],
    device const uint*  sets_d  [[buffer(4)]],
    device uint4*       uq      [[buffer(5)]],
    device atomic_uint* ctl     [[buffer(6)]],
    device uint*        stack   [[buffer(7)]],
    device uint*        p_head  [[buffer(8)]],
    device uint*        p_pref  [[buffer(9)]],
    device uint*        p_tokj  [[buffer(10)]],
    device uint*        p_thi   [[buffer(11)]],
    device uint*        p_pay   [[buffer(12)]],
    device uint*        ncount  [[buffer(13)]],
    device uint2*       uerr    [[buffer(14)]],
    device const uint*  lvl     [[buffer(15)]],
    device const uint*  jt_d    [[buffer(16)]],
    device uint2*       ustat   [[buffer(17)]],
    constant ParseParams& P     [[buffer(18)]],
    uint tid [[thread_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint tgsize [[threads_per_threadgroup]]
) {
    threadgroup uint2 tg_prog[PROG_MAX];
    threadgroup uint sets[SETS_MAX * 4];
    threadgroup ushort tg_jt[JT_MAX * 128];
    for (uint i = lid; i < P.prog_len; i += tgsize) tg_prog[i] = prog[i];
    for (uint i = lid; i < P.sets_len; i += tgsize) sets[i] = sets_d[i];
    for (uint i = lid; i < P.jt_len; i += tgsize) tg_jt[i] = ushort(jt_d[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint idx = lvl[P.level] + tid;
    if (idx >= lvl[P.level + 1]) return;
    uint4 u = uq[idx];
    uint pos = u.x, end = u.y, par = u.z;
    device uint* stk = stack + (ulong)idx * P.stack_words;
    uint cap = P.stack_words;
    uint sp = 0, fp = NONE, maxsp = 0;
    uint pc = P.entry_pc[u.w & 0xFFu];
    // Nodes the parent unit already created at this unit's first token occupy j = 0..jbase-1.
    uint last_tok = pos, jcnt = (u.w >> 8) - 1u, cbase = 0, cleft = 0;
    uint fail = 0, fail_pos = 0;
    bool halt = false;
    uint fuel0 = 4096u + 400u * (end - pos);
    uint fuel = fuel0;
    while (!halt) {
        if (fuel-- == 0) { fail = ERR_FUEL | pc; fail_pos = pos; break; }
        uint2 ins = tg_prog[pc];
        uint op = ins.x & 0xFFu, a = (ins.x >> 8) & 0xFFFu, b = ins.x >> 20, t = ins.y & 0xFFFFFu, c3 = ins.y >> 20;
        switch (op) {
            case OP_JMP: pc = t; break;
            case OP_CALL:
                if (sp + 1 > cap) FAIL(ERR_STACK)
                stk[sp++] = pc + 1; pc = t; maxsp = max(maxsp, sp); break;
            case OP_RET:
                if (sp == 0) { halt = true; break; }
                pc = stk[--sp]; break;
            case OP_IF: case OP_IFN: {
                uint c0 = cls_at(cls, pos, end);
                bool ok = in_set(sets, a, c0);
                if (ok && b != 0) {
                    uint p1 = pos + glue(c0);
                    uint c1 = cls_at(cls, p1, end);
                    ok = in_set(sets, b, c1);
                    if (ok && c3 != 0) ok = in_set(sets, c3, cls_at(cls, p1 + glue(c1), end));
                }
                pc = (ok == (op == OP_IF)) ? t : pc + 1;
                break;
            }
            case OP_EXP: {
                uint c0 = cls_at(cls, pos, end);
                if (!in_set(sets, a, c0)) FAIL(pc)
                pos += glue(c0); pc++; break;
            }
            case OP_ADV: pos += glue(cls_at(cls, pos, end)); pc++; break;
            case OP_OPEN: {
                if (pos >= end) FAIL(ERR_EOF_NODE)
                if (sp + 4 > cap) FAIL(ERR_STACK)
                maxsp = max(maxsp, sp + 4);
                uint rec;
                if (!alloc_rec(cbase, cleft, ctl, P, rec)) FAIL(ERR_POOL)
                if (pos == last_tok) jcnt++; else { last_tok = pos; jcnt = 0; }
                if (jcnt >= MAX_J) FAIL(ERR_J)
                uint tokj = (pos << 3) | jcnt;
                p_head[rec] = a; p_pref[rec] = par; p_tokj[rec] = tokj; p_thi[rec] = pos; p_pay[rec] = NONE;
                ncount[pos] = jcnt + 1;
                stk[sp] = rec; stk[sp + 1] = par; stk[sp + 2] = 0; stk[sp + 3] = fp;
                fp = sp; sp += 4;
                par = tokj; pc++; break;
            }
            case OP_CLOSE: {
                uint rec = stk[fp];
                par = stk[fp + 1];
                sp = fp; fp = stk[fp + 3];
                if (pos <= (p_tokj[rec] >> 3)) FAIL(ERR_EMPTY_NODE)
                p_thi[rec] = pos; pc++; break;
            }
            case OP_LEAF: {
                if (pos >= end) FAIL(ERR_EOF_NODE)
                uint rec;
                if (!alloc_rec(cbase, cleft, ctl, P, rec)) FAIL(ERR_POOL)
                if (pos == last_tok) jcnt++; else { last_tok = pos; jcnt = 0; }
                if (jcnt >= MAX_J) FAIL(ERR_J)
                uint g = glue(cls[pos]);
                p_head[rec] = a; p_pref[rec] = par; p_tokj[rec] = (pos << 3) | jcnt; p_thi[rec] = pos + g;
                p_pay[rec] = aux[pos];
                ncount[pos] = jcnt + 1;
                pos += g; pc++; break;
            }
            case OP_SETK: { uint rec = stk[fp]; p_head[rec] = (p_head[rec] & 0xFFFF0000u) | a; pc++; break; }
            case OP_FLAG: { uint rec = stk[fp]; p_head[rec] |= t << 16; pc++; break; }
            case OP_PAYTOK: { uint rec = stk[fp]; p_pay[rec] = pos < end ? aux[pos] : NONE; pc++; break; }
            case OP_PAYIMM: { uint rec = stk[fp]; p_pay[rec] = t; pc++; break; }
            case OP_PAYPOS: { uint rec = stk[fp]; p_pay[rec] = pos; pc++; break; }
            case OP_CNTINC: stk[fp + 2]++; pc++; break;
            case OP_PAYCNT: { uint rec = stk[fp]; p_pay[rec] = stk[fp + 2]; pc++; break; }
            case OP_SKIPG: {
                if (!is_open_c(cls_at(cls, pos, end))) FAIL(ERR_SKIPG)
                pos = tm[pos] + 1; pc++; break;
            }
            case OP_SKIPX: {
                uint p = pos, ang = 0;
                while (p < end) {
                    uint c = cls[p];
                    if (is_open_c(c)) { p = tm[p] + 1; continue; }
                    if (is_close_c(c)) break;
                    if (ang == 0 && in_set(sets, a, c)) break;
                    if (b & 1u) {
                        if (c == C_COLONCOLON && cls_at(cls, p + 2, end) == C_LT) { ang++; p += 3; continue; }
                        if (ang > 0) { if (c == C_LT) ang++; else if (c == C_GT) ang--; }
                    }
                    p += glue(c);
                }
                if (p == pos) FAIL(ERR_SKIPX)
                pos = p; pc++; break;
            }
            case OP_ENTER: {
                if (!is_open_c(cls_at(cls, pos, end))) FAIL(ERR_ENTER)
                if (sp + 1 > cap) FAIL(ERR_STACK)
                stk[sp++] = end; end = tm[pos]; pos++; pc++; break;
            }
            case OP_EXIT: {
                if (pos != end) FAIL(ERR_EXIT)
                pos++; end = stk[--sp]; pc++; break;
            }
            case OP_TOEND: pos = end; pc++; break;
            case OP_SPAWN: {
                if (cls_at(cls, pos, end) != C_LBRACE) FAIL(pc)
                uint m = tm[pos];
                if (m - pos >= P.split_min) {
                    uint q = atomic_fetch_add_explicit(&ctl[CTL_QTAIL], 1u, memory_order_relaxed);
                    if (q >= P.unit_cap) FAIL(ERR_QUEUE)
                    uq[q] = uint4(pos + 1, m, par, ENTRY_ITEMS);
                    pos = m + 1; pc = t;
                } else pc++;
                break;
            }
            case OP_ERR: FAIL(pc)
            case OP_IFX: {
                bool ok = lookahead(a, b, cls, tm, sets, pos, end);
                pc = (ok != ((c3 & 1u) != 0)) ? t : pc + 1;
                break;
            }
            case OP_SPLITIF: {
                if (end - pos < P.split_big) { pc++; break; }
                uint cs = pos, p = pos;
                bool any = false, prev_sep = false;
                while (p < end) {
                    uint c = cls[p];
                    if (prev_sep && p - cs >= P.chunk && in_set(sets, SETID_ITEM_START, c)) {
                        uint q = atomic_fetch_add_explicit(&ctl[CTL_QTAIL], 1u, memory_order_relaxed);
                        if (q >= P.unit_cap) { pos = p; fail = ERR_QUEUE; fail_pos = p; halt = true; break; }
                        uq[q] = uint4(cs, p, par, ENTRY_ITEMS | ((cs == last_tok ? jcnt + 1u : 0u) << 8));
                        cs = p; any = true;
                    }
                    if (is_open_c(c)) { prev_sep = (c == C_LBRACE); p = tm[p] + 1; }
                    else { prev_sep = (c == C_SEMI); p += glue(c); }
                }
                if (halt) break;
                if (!any) { pc++; break; }
                uint q = atomic_fetch_add_explicit(&ctl[CTL_QTAIL], 1u, memory_order_relaxed);
                if (q >= P.unit_cap) FAIL(ERR_QUEUE)
                uq[q] = uint4(cs, end, par, ENTRY_ITEMS | ((cs == last_tok ? jcnt + 1u : 0u) << 8));
                pos = end; pc = t; break;
            }
            case OP_SWITCH: pc = tg_jt[(a << 7) + cls_at(cls, pos, end)]; break;
            case OP_ATTR: {
                if (pos >= end) FAIL(ERR_EOF_NODE)
                uint lb = pos + 1 + (cls_at(cls, pos + 1, end) == C_BANG ? 1u : 0u);
                if (cls_at(cls, lb, end) != C_LBRACK) FAIL(ERR_ENTER)
                uint m = tm[lb];
                uint rec;
                if (!alloc_rec(cbase, cleft, ctl, P, rec)) FAIL(ERR_POOL)
                if (pos == last_tok) jcnt++; else { last_tok = pos; jcnt = 0; }
                if (jcnt >= MAX_J) FAIL(ERR_J)
                p_head[rec] = a | (lb != pos + 1 ? 0x10000u : 0u);
                p_pref[rec] = par; p_tokj[rec] = (pos << 3) | jcnt; p_thi[rec] = m + 1;
                p_pay[rec] = (lb + 1 < m) ? aux[lb + 1] : NONE;
                ncount[pos] = jcnt + 1;
                pos = m + 1; pc++; break;
            }
            default: FAIL(ERR_STACK)
        }
    }
    for (uint k = 0; k < cleft; k++) p_head[cbase + k] = 0;
    uerr[idx] = uint2(fail != 0 ? fail_pos : NONE, fail);
    ustat[idx] = uint2(fuel0 - fuel, maxsp);
}

// Level 0 = files.
kernel void syn_init_units(
    device const uint*  file_tok [[buffer(0)]],
    device uint4*       uq       [[buffer(1)]],
    device atomic_uint* ctl      [[buffer(2)]],
    device uint*        lvl      [[buffer(3)]],
    device const uint*  file_err [[buffer(4)]],
    constant uint&      n_files  [[buffer(5)]],
    uint f [[thread_position_in_grid]]
) {
    // Files with delimiter errors are not parsed (their token trees are unusable): empty unit.
    if (f < n_files) uq[f] = uint4(file_tok[f], file_err[f] == NONE ? file_tok[f + 1] : file_tok[f], NONE, ENTRY_FILE);
    if (f == 0) {
        atomic_store_explicit(&ctl[CTL_QTAIL], n_files, memory_order_relaxed);
        atomic_store_explicit(&ctl[CTL_CHUNK], 0u, memory_order_relaxed);
        atomic_store_explicit(&ctl[CTL_OVERFLOW], 0u, memory_order_relaxed);
        lvl[0] = 0;
    }
}

// Closes level `level - 1`: level `level` runs over everything queued since.
kernel void syn_parse_plan(
    device uint*        lvl   [[buffer(0)]],
    device atomic_uint* ctl   [[buffer(1)]],
    device uint*        args  [[buffer(2)]],
    constant uint2&     p     [[buffer(3)]]   // (level, unit_cap)
) {
    uint end = min(atomic_load_explicit(&ctl[CTL_QTAIL], memory_order_relaxed), p.y);
    uint start = lvl[p.x];
    lvl[p.x + 1] = end;
    args[3 * p.x] = (end - start + PARSE_TG - 1u) / PARSE_TG;
    args[3 * p.x + 1] = 1; args[3 * p.x + 2] = 1;
}

// Dispatch arguments for the relocation pass: one thread per pool record.
kernel void syn_arena_plan(
    device atomic_uint* ctl  [[buffer(0)]],
    device uint*        args [[buffer(1)]],
    constant uint&      pool_cap [[buffer(2)]]
) {
    uint used = min(atomic_load_explicit(&ctl[CTL_CHUNK], memory_order_relaxed) * CHUNK, pool_cap);
    args[0] = (used + 255u) / 256u; args[1] = 1; args[2] = 1;
}

// Final pre-order arena: node position = S[start token] + j, size from S[end token].
kernel void syn_relocate(
    device const uint*  p_head [[buffer(0)]],
    device const uint*  p_pref [[buffer(1)]],
    device const uint*  p_tokj [[buffer(2)]],
    device const uint*  p_thi  [[buffer(3)]],
    device const uint*  p_pay  [[buffer(4)]],
    device const uint*  S      [[buffer(5)]],
    device uint*        o_head [[buffer(6)]],
    device uint*        o_par  [[buffer(7)]],
    device uint*        o_size [[buffer(8)]],
    device uint*        o_lo   [[buffer(9)]],
    device uint*        o_hi   [[buffer(10)]],
    device uint*        o_pay  [[buffer(11)]],
    device atomic_uint* ctl    [[buffer(12)]],
    constant uint2&     caps     [[buffer(13)]],   // (pool_cap, nodes_cap)
    uint r [[thread_position_in_grid]]
) {
    uint used = min(atomic_load_explicit(&ctl[CTL_CHUNK], memory_order_relaxed) * CHUNK, caps.x);
    if (r >= used) return;
    uint head = p_head[r];
    if (head == 0) return;
    uint tokj = p_tokj[r];
    uint t = tokj >> 3;
    uint at = S[t] + (tokj & 7u);
    if (at >= caps.y) return;   // arena too small: the host sees total > nodes_cap and re-runs this pass
    uint hi = p_thi[r];
    o_head[at] = head; o_lo[at] = t; o_hi[at] = hi; o_pay[at] = p_pay[r];
    o_size[at] = S[hi] - at;
    uint pr = p_pref[r];
    o_par[at] = pr == NONE ? NONE : S[pr >> 3] + (pr & 7u);
}

// ---- body table: the opaque nodes a later pass can expand on demand -----------------------------------------------

inline bool is_body_kind(uint kind) { return kind >= BODY_KIND_FIRST && kind <= BODY_KIND_LAST; }

kernel void syn_body_flags(
    device const uint* head  [[buffer(0)]],
    device uint*       flags [[buffer(1)]],
    constant uint&     n     [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) flags[i] = is_body_kind(head[i] & 0xFFFFu) ? 1u : 0u;
}

// Unit descriptors for the selected body nodes: (tok_lo, tok_hi, owner_ref, entry | jbase << 8). The body node is a
// leaf that starts at the unit's first token, so the unit's own nodes start at j = 1.
kernel void syn_body_units(
    device const uint*  sel    [[buffer(0)]],
    device const uint*  head   [[buffer(1)]],
    device const uint*  tok_lo [[buffer(2)]],
    device const uint*  tok_hi [[buffer(3)]],
    device const uint*  count  [[buffer(4)]],
    device uint4*       units  [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= count[0]) return;
    uint node = sel[i];
    uint kind = head[node] & 0xFFFFu;
    units[i] = uint4(tok_lo[node], tok_hi[node], tok_lo[node] << 3, (ENTRY_BODY_BASE + (kind - BODY_KIND_FIRST)) | (1u << 8));
}
