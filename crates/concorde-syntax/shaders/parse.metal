// The parser machine: one thread per unit runs a bytecode program (see isa.rs) with an explicit stack in device
// memory. Nodes go to a chunked record pool in creation order. A record knows its parent record and its first token;
// its final pre-order position is (scan of per-token node counts)[first token] + (number of ancestors that start at
// the same token), computed after all units finished (arena.metal).

struct ParseParams {
    uint n_tokens; uint unit_cap; uint pool_cap; uint stack_words;
    uint split_min; uint level; uint prog_len; uint sets_len;
    uint jt_len; uint split_big; uint chunk; uint pad2;
    uint entry_pc[16];
};

__attribute__((always_inline)) inline bool alloc_rec(thread uint& cbase, thread uint& cleft, device atomic_uint* ctl, constant ParseParams& P,
                      thread uint& rec) {
    if (cleft == 0) {
        uint ch = atomic_fetch_add_explicit(&ctl[CTL_CHUNK], 1u, memory_order_relaxed);
        if ((ch + 1u) * CHUNK > P.pool_cap) return false;
        cbase = ch * CHUNK; cleft = CHUNK;
    }
    rec = cbase++; cleft--;
    return true;
}

// Class of the terminal at p through a register window of eight classes (one 8-byte load per eight tokens).
__attribute__((always_inline)) inline uint cls_w(device const uchar* cls, thread ulong& win, thread uint& wbase, uint p, uint end) {
    if (p >= end) return C_EOF;
    uint off = p - wbase;
    if (off >= 8u) {
        wbase = p & ~7u;
        win = *((device const ulong*)(cls + wbase));
        off = p - wbase;
    }
    return uint((win >> (off * 8u)) & 0xFFu);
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
    device uint*        p_tok   [[buffer(10)]],
    device uint*        p_thi   [[buffer(11)]],
    device uint*        p_pay   [[buffer(12)]],
    device uint2*       uerr    [[buffer(13)]],
    device const uint*  lvl     [[buffer(14)]],
    device const uint*  jt_d    [[buffer(15)]],
    device uint2*       ustat   [[buffer(16)]],
    constant ParseParams& P     [[buffer(17)]],
    device const uchar* tf      [[buffer(18)]],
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
    uint lastrec = NONE, lasttok = 0, ctx = 0, blkpos = NONE, cbase = 0, cleft = 0;
    ulong win = 0; uint wbase = 0xFFFFFFF8u;
    uint fail = 0, fail_pos = 0;
    bool halt = false;
    // Fuel (docs/GPU-SAFETY.md): the unit's own budget, as the CPU twin's (`isa::unit_fuel`), and the command
    // buffer's `gf`, charged by every instruction and every step of the scans an instruction makes. Its cap is what is
    // left of the buffer's path budget (PATH_MAX steps for the longest unit of each level in a row; `syn_parse_plan`
    // adds them up), its steps beyond UNIT_FUEL_FREE come from the pool, in runs doubling up to UNIT_FUEL_CHUNK. Running
    // out of either empties the pool, which fails the parse, and a unit that starts after that stops at once.
    uint fuel0 = UNIT_FUEL_BASE + UNIT_FUEL_PER_TOKEN * min(end - pos, (UNIT_FUEL_MAX - UNIT_FUEL_BASE) / UNIT_FUEL_PER_TOKEN);
    uint fuel = fuel0;
    uint path_cap = PATH_MAX - min(atomic_load_explicit(&ctl[CTL_PATH], memory_order_relaxed), PATH_MAX);
    GpuFuel gf = fuel_begin_chunk(&ctl[CTL_POOL], path_cap, UNIT_FUEL_FREE, UNIT_FUEL_CHUNK);
    if (!fuel_alive(&ctl[CTL_POOL])) { fail = ERR_FUEL | pc; fail_pos = pos; halt = true; }
    while (!halt) {
        if (fuel-- == 0) { fail = ERR_FUEL | pc; fail_pos = pos; fuel_drain(gf); break; }
        if (!fuel_take(gf)) { fail = ERR_FUEL | pc; fail_pos = pos; break; }
        uint2 ins = tg_prog[pc];
        uint op = ins.x & 0xFFu, a = (ins.x >> 8) & 0xFFFu, b = ins.x >> 20, t = ins.y & 0xFFFFFu, c3 = ins.y >> 20;
        switch (op) {
            case OP_JMP: pc = t; break;
            case OP_CALL:
                if (sp + 1 > cap) FAIL(ERR_STACK)
                stk[sp++] = (pc + 1) | (ctx << 12); pc = t; maxsp = max(maxsp, sp); break;
            case OP_CALLX:
                if (sp + 1 > cap) FAIL(ERR_STACK)
                stk[sp++] = (pc + 1) | (ctx << 12); pc = t; maxsp = max(maxsp, sp);
                ctx = (ctx & ~b) | (a & b); break;
            case OP_RET: {
                if (sp == 0) { halt = true; break; }
                uint w = stk[--sp];
                pc = w & 0xFFFu; ctx = w >> 12; break;
            }
            case OP_CTX: ctx = (ctx & ~b) | (a & b); pc++; break;
            case OP_BLKMARK:
                if (a == 1u) blkpos = NONE;
                else if ((ctx & CTX_STMT) != 0u && (a == 0u || (ctx & CTX_ARM) == 0u)) blkpos = pos;
                pc++; break;
            case OP_IF: case OP_IFN: {
                uint c0 = cls_w(cls, win, wbase, pos, end);
                bool ok = in_set(sets, a, c0);
                if (ok && b != 0) {
                    uint p1 = pos + glue(c0);
                    uint c1 = cls_w(cls, win, wbase, p1, end);
                    ok = in_set(sets, b, c1);
                    if (ok && c3 != 0) ok = in_set(sets, c3, cls_w(cls, win, wbase, p1 + glue(c1), end));
                }
                pc = (ok == (op == OP_IF)) ? t : pc + 1;
                break;
            }
            case OP_EXP: {
                uint c0 = cls_w(cls, win, wbase, pos, end);
                if (!in_set(sets, a, c0)) FAIL(pc)
                pos += glue(c0); pc++; break;
            }
            case OP_ADV: pos += glue(cls_w(cls, win, wbase, pos, end)); pc++; break;
            case OP_OPEN: {
                if (pos >= end) FAIL(ERR_EOF_NODE)
                if (sp + 4 > cap) FAIL(ERR_STACK)
                maxsp = max(maxsp, sp + 4);
                uint rec;
                if (!alloc_rec(cbase, cleft, ctl, P, rec)) FAIL(ERR_POOL)
                p_head[rec] = a; p_pref[rec] = par; p_tok[rec] = pos; p_thi[rec] = pos; p_pay[rec] = NONE;
                stk[sp] = pos; stk[sp + 1] = par; stk[sp + 2] = 0; stk[sp + 3] = fp;
                fp = sp; sp += 4;
                par = rec; pc++; break;
            }
            case OP_WRAP: {
                if (lastrec == NONE) FAIL(ERR_WRAP)
                if (sp + 4 > cap) FAIL(ERR_STACK)
                maxsp = max(maxsp, sp + 4);
                uint rec;
                if (!alloc_rec(cbase, cleft, ctl, P, rec)) FAIL(ERR_POOL)
                uint tok = lasttok;
                p_head[rec] = a; p_pref[rec] = par; p_tok[rec] = tok; p_thi[rec] = pos; p_pay[rec] = NONE;
                p_pref[lastrec] = rec;
                stk[sp] = tok; stk[sp + 1] = par; stk[sp + 2] = 0; stk[sp + 3] = fp;
                fp = sp; sp += 4;
                par = rec; pc++; break;
            }
            case OP_CLOSE: {
                uint rec = par;
                uint tok = stk[fp];
                par = stk[fp + 1];
                sp = fp; fp = stk[fp + 3];
                if (pos <= tok) FAIL(ERR_EMPTY_NODE)
                p_thi[rec] = pos; lastrec = rec; lasttok = tok; pc++; break;
            }
            case OP_LEAF: case OP_LEAFPOS: {
                if (pos >= end) FAIL(ERR_EOF_NODE)
                uint rec;
                if (!alloc_rec(cbase, cleft, ctl, P, rec)) FAIL(ERR_POOL)
                uint g = glue(cls_w(cls, win, wbase, pos, end));
                p_head[rec] = a; p_pref[rec] = par; p_tok[rec] = pos; p_thi[rec] = pos + g;
                p_pay[rec] = op == OP_LEAF ? aux[pos] : pos;
                lastrec = rec; lasttok = pos;
                pos += g; pc++; break;
            }
            case OP_SETK: { uint rec = par; p_head[rec] = (p_head[rec] & 0xFFFF0000u) | a; pc++; break; }
            case OP_FLAG: { uint rec = par; p_head[rec] |= t << 16; pc++; break; }
            case OP_PAYTOK: { uint rec = par; p_pay[rec] = pos < end ? aux[pos] : NONE; pc++; break; }
            case OP_PAYIMM: { uint rec = par; p_pay[rec] = t; pc++; break; }
            case OP_PAYPOS: { uint rec = par; p_pay[rec] = pos - a; pc++; break; }
            case OP_CNTINC: stk[fp + 2]++; pc++; break;
            case OP_PAYCNT: { p_pay[par] = stk[fp + 2]; pc++; break; }
            case OP_SKIPG: {
                if (!is_open_c(cls_at(cls, pos, end))) FAIL(ERR_SKIPG)
                pos = tm[pos] + 1; pc++; break;
            }
            case OP_SKIPX: {
                uint p = pos, ang = 0;
                while (p < end) {
                    if (!fuel_take(gf)) break;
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
            case OP_SKIPSET: {
                while (pos < end) {
                    if (!fuel_take(gf)) break;
                    uint c = cls[pos];
                    if (!in_set(sets, a, c)) break;
                    pos += glue(c);
                }
                pc++; break;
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
                bool ok = lookahead(a, b, cls, tm, sets, pos, end, ctx, blkpos, gf);
                pc = (ok != ((c3 & 1u) != 0)) ? t : pc + 1;
                break;
            }
            case OP_SPLITIF: {
                if (end - pos < P.split_big) { pc++; break; }
                uint cs = pos, p = pos;
                bool any = false, prev_sep = false;
                while (p < end) {
                    if (!fuel_take(gf)) break;
                    uint c = cls[p];
                    if (prev_sep && p - cs >= P.chunk && in_set(sets, SETID_ITEM_START, c)) {
                        uint q = atomic_fetch_add_explicit(&ctl[CTL_QTAIL], 1u, memory_order_relaxed);
                        if (q >= P.unit_cap) { pos = p; fail = ERR_QUEUE; fail_pos = p; halt = true; break; }
                        uq[q] = uint4(cs, p, par, ENTRY_ITEMS);
                        cs = p; any = true;
                    }
                    if (is_open_c(c)) { prev_sep = (c == C_LBRACE); p = tm[p] + 1; }
                    else { prev_sep = (c == C_SEMI); p += glue(c); }
                }
                if (halt) break;
                if (!any) { pc++; break; }
                uint q = atomic_fetch_add_explicit(&ctl[CTL_QTAIL], 1u, memory_order_relaxed);
                if (q >= P.unit_cap) FAIL(ERR_QUEUE)
                uq[q] = uint4(cs, end, par, ENTRY_ITEMS);
                pos = end; pc = t; break;
            }
            case OP_SPLITBODY: {
                if (a == 4u) {
                    bool ovf = false;
                    uint cuts = 0;
                    uint chain_end = scan_else_chain(cls, tm, sets, pos, end, par, P.chunk, uq, ctl, P.unit_cap, false, ovf, cuts, gf);
                    if (chain_end - pos < P.split_big || cuts == 0u) { pc++; break; }
                    scan_else_chain(cls, tm, sets, pos, end, par, P.chunk, uq, ctl, P.unit_cap, true, ovf, cuts, gf);
                    if (ovf) FAIL(ERR_QUEUE)
                    pos = chain_end; pc = t; break;
                }
                if (end - pos < P.split_big) { pc++; break; }
                bool ovf = false;
                uint n = scan_cuts(a, cls, tm, sets, pos, end, par, P.chunk, uq, ctl, P.unit_cap, false, ovf, gf);
                if (n == 0u || n == SPLIT_ABORT) {
                    // A nested block without safe cuts still becomes a unit of its own (the unit's own block does not).
                    if (a == 0u && (ctx & CTX_TOP) == 0u) {
                        if (!queue_chunk(uq, ctl, P.unit_cap, pos, end, par, ENTRY_STMTS)) FAIL(ERR_QUEUE)
                        pos = end; pc = t; break;
                    }
                    pc++; break;
                }
                scan_cuts(a, cls, tm, sets, pos, end, par, P.chunk, uq, ctl, P.unit_cap, true, ovf, gf);
                if (ovf) FAIL(ERR_QUEUE)
                pos = end; pc = t; break;
            }
            case OP_SWITCH: case OP_SWITCHX: {
                uint v = op == OP_SWITCH ? cls_w(cls, win, wbase, pos, end)
                         : (b == X_STMT_KIND ? stmt_kind(cls, tm, sets, pos, end, gf)
                            : (b == X_PATH_KIND ? path_kind(cls, tm, sets, pos, end, ctx, gf) : 0u));
                uint np = tg_jt[(a << 7) + v];
                if (np == JT_RET) {
                    if (sp == 0) { halt = true; break; }
                    uint w = stk[--sp];
                    pc = w & 0xFFFu; ctx = w >> 12; break;
                }
                pc = np; break;
            }
            case OP_PATH: {
                uint p = pos;
                bool global = cls_at(cls, p, end) == C_COLONCOLON;
                if (global) p += 2;
                uint first = p, nseg = 0;
                bool ok = in_set(sets, SETID_PATHSEG, cls_at(cls, p, end));
                if (ok) {
                    nseg = 1; p++;
                    while (cls_at(cls, p, end) == C_COLONCOLON) {
                        if (!fuel_take(gf)) { ok = false; break; }
                        if (!in_set(sets, SETID_PATHSEG, cls_at(cls, p + 2, end))) { ok = false; break; }
                        nseg++; p += 3;
                    }
                }
                if (ok && b == 1u) { uint nc = cls_at(cls, p, end); ok = nc != C_LT && nc != C_LPAREN && nc != C_BANG; }
                if (!ok) { pc = t; break; }
                uint node;
                if (!alloc_rec(cbase, cleft, ctl, P, node)) FAIL(ERR_POOL)
                p_head[node] = a | (global ? (F_GLOBAL << 16) : 0u); p_pref[node] = par; p_tok[node] = pos; p_thi[node] = p; p_pay[node] = NONE;
                uint s = first;
                for (uint i = 0; i < nseg; i++, s += 3) {
                    uint rec;
                    if (!alloc_rec(cbase, cleft, ctl, P, rec)) FAIL(ERR_POOL)
                    p_head[rec] = K_PATH_SEG; p_pref[rec] = node; p_tok[rec] = s; p_thi[rec] = s + 1; p_pay[rec] = aux[s];
                }
                if (halt) break;
                lastrec = node; lasttok = pos; pos = p; pc++; break;
            }
            case OP_BINOP: {
                BinOp o = binop_decode(cls, tf, pos, end);
                if (o.kind == 0u || o.lp < (ctx & CTX_MINP_MASK) || pos == blkpos) { pc = t; break; }
                if (lastrec == NONE) FAIL(ERR_WRAP)
                if (sp + 5 > cap) FAIL(ERR_STACK)
                maxsp = max(maxsp, sp + 5);
                uint rec;
                if (!alloc_rec(cbase, cleft, ctl, P, rec)) FAIL(ERR_POOL)
                uint tok = lasttok;
                p_head[rec] = o.kind | (o.flags << 16); p_pref[rec] = par; p_tok[rec] = tok; p_thi[rec] = pos; p_pay[rec] = NONE;
                p_pref[lastrec] = rec;
                stk[sp] = tok; stk[sp + 1] = par; stk[sp + 2] = 0; stk[sp + 3] = fp;
                fp = sp; sp += 4;
                par = rec;
                pos += o.len;
                if (o.kind == K_E_CAST) pc = a;
                else if (o.kind == K_E_RANGE) pc = b;
                else {
                    stk[sp++] = (pc + 1) | (ctx << 12);
                    ctx = (ctx & ~(CTX_MINP_MASK | CTX_STMT)) | o.rp;
                    pc = c3;
                }
                break;
            }
            case OP_ATTR: {
                if (pos >= end) FAIL(ERR_EOF_NODE)
                uint lb = pos + 1 + (cls_at(cls, pos + 1, end) == C_BANG ? 1u : 0u);
                if (cls_at(cls, lb, end) != C_LBRACK) FAIL(ERR_ENTER)
                uint m = tm[lb];
                uint rec;
                if (!alloc_rec(cbase, cleft, ctl, P, rec)) FAIL(ERR_POOL)
                p_head[rec] = a | (lb != pos + 1 ? 0x10000u : 0u);
                p_pref[rec] = par; p_tok[rec] = pos; p_thi[rec] = m + 1;
                p_pay[rec] = (lb + 1 < m) ? aux[lb + 1] : NONE;
                lastrec = rec; lasttok = pos;
                pos = m + 1; pc++; break;
            }
            default: FAIL(ERR_STACK)
        }
    }
    for (uint k = 0; k < cleft; k++) p_head[cbase + k] = 0;
    // The steps this unit took against the path budget (the longest unit of the level counts).
    atomic_fetch_max_explicit(&ctl[CTL_LVLMAX], path_cap - (gf.left + gf.run), memory_order_relaxed);
    uerr[idx] = uint2(fail != 0 ? fail_pos : NONE, fail);
    ustat[idx] = uint2(fuel0 - fuel, maxsp);
}
