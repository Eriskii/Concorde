// Cutting big groups into independently parseable chunks (OP_SPLITBODY). Only boundaries that are certain are used:
// the scanners look at depth-0 terminals (nested groups are skipped through the token tree) and give up
// (no cuts at all) when a construct could hide a separator, so a cut never lands inside a statement or element.

#define SPLIT_ABORT 0xFFFFFFFFu

inline bool queue_chunk(device uint4* uq, device atomic_uint* ctl, uint unit_cap, uint lo, uint hi, uint par, uint entry) {
    uint q = atomic_fetch_add_explicit(&ctl[CTL_QTAIL], 1u, memory_order_relaxed);
    if (q >= unit_cap) return false;
    uq[q] = uint4(lo, hi, par, entry);
    return true;
}

// Skips the type after `as` starting at p (only as much as can hide a comma: `Vec<A, B>`, `fn(A, B)`), returns its end.
__attribute__((always_inline)) inline uint skip_cast_type(device const uchar* cls, device const uint* tm, threadgroup const uint* sets, uint p, uint end,
                           thread GpuFuel& gf) {
    for (;;) {
        if (!fuel_take(gf)) return p;
        uint c = cls_at(cls, p, end);
        if (c == C_AMP || c == C_STAR || c == C_KW_MUT || c == C_KW_CONST || c == C_LIFETIME || c == C_KW_DYN) { p++; continue; }
        if (c == C_DYN_2015) {
            // `dyn` in 2015: a trait object when a bound follows (`dyn_2015_bound` in cpu/split.rs).
            uint n = cls_at(cls, p + 1, end);
            if (in_set(sets, SETID_PATHSEG, n) || n == C_LIFETIME || n == C_QUESTION || n == C_KW_FOR || n == C_LPAREN) { p++; continue; }
        }
        break;
    }
    uint c = cls_at(cls, p, end);
    if (c == C_KW_FN) {
        p++;
        if (cls_at(cls, p, end) == C_LPAREN) p = tm[p] + 1;
        if (cls_at(cls, p, end) == C_ARROW) p = skip_cast_type(cls, tm, sets, p + 2, end, gf);
        return p;
    }
    if (c == C_LPAREN || c == C_LBRACK) return tm[p] + 1;
    if (!in_set(sets, SETID_PATHSEG, c)) return p;
    p++;
    for (;;) {
        if (!fuel_take(gf)) return p;
        uint n = cls_at(cls, p, end);
        if (n == C_LT) { p = skip_angles(cls, tm, p, end, gf); continue; }
        if (n == C_COLONCOLON) {
            uint c2 = cls_at(cls, p + 2, end);
            if (c2 == C_LT) { p = skip_angles(cls, tm, p + 2, end, gf); continue; }
            if (in_set(sets, SETID_PATHSEG, c2)) { p += 3; continue; }
        }
        return p;
    }
}

// Tokens after which a `|` is a binary operator and a `<` a comparison: ends of operands.
inline bool ends_operand(uint c) {
    return c == C_IDENT || (c >= C_LIT_INT && c <= C_LIT_OTHER) || c == C_RPAREN || c == C_RBRACK || c == C_RBRACE ||
           c == C_QUESTION || c == C_KW_TRUE || c == C_KW_FALSE || c == C_KW_SELF_LOWER || c == C_KW_SELF_UPPER ||
           c == C_KW_AWAIT || c == C_UNDERSCORE || c == C_KW_CRATE || c == C_KW_SUPER ||
           c == C_MACRO_RULES || c == C_KW_RAW || c == C_KW_UNION || c == C_KW_SAFE || c == C_KW_AUTO || c == C_KW_DEFAULT ||
           c == C_KW_BUILTIN || c == C_DYN_2015 || c == C_REUSE || c == C_PIN;
}

// Advances over one expression-level item at depth 0 while looking for a separator: groups, turbofish, casts,
// closure parameter lists and qualified paths are consumed whole so a comma inside them is never taken as a
// separator. `prev_op`: the previous item ended an operand. Returns the new position; stops without consuming
// when it sees a depth-0 COMMA.
__attribute__((always_inline)) inline uint scan_expr_item(device const uchar* cls, device const uint* tm, threadgroup const uint* sets, uint p,
                           uint end, thread bool& prev_op, thread GpuFuel& gf) {
    uint c = cls[p];
    if (is_open_c(c)) { prev_op = true; return tm[p] + 1; }
    if (c == C_HASH && cls_at(cls, p + 1, end) == C_LBRACK) { prev_op = false; return tm[p + 1] + 1; }
    if (c == C_COLONCOLON && cls_at(cls, p + 2, end) == C_LT) { prev_op = true; return skip_angles(cls, tm, p + 2, end, gf); }
    if (c == C_KW_AS) { prev_op = true; return skip_cast_type(cls, tm, sets, p + 1, end, gf); }
    if (c == C_PIPE && !prev_op) {
        // closure parameters: skip to the closing `|`, then a return type (`-> Result<A, B>` hides a comma)
        uint q = p + 1;
        if (cls_at(cls, q, end) != C_PIPE) {
            while (q < end) {
                if (!fuel_take(gf)) break;
                uint d = cls[q];
                if (d == C_PIPE) break;
                q = is_open_c(d) ? tm[q] + 1 : q + glue(d);
            }
        }
        q++;
        if (cls_at(cls, q, end) == C_ARROW) q = skip_cast_type(cls, tm, sets, q + 2, end, gf);
        prev_op = false;
        return q;
    }
    if (c == C_LT && !prev_op) { prev_op = false; return skip_angles(cls, tm, p, end, gf); }
    prev_op = ends_operand(c);
    return p + glue(c);
}

// kind 0: statements (cut after a depth-0 `;`, or after a `{..}` group that is followed by a token that can only
// start a new statement); 1: comma separated expressions; 2: match arms; 3: struct literal fields.
// Returns the number of cuts, or SPLIT_ABORT. With `emit`, queues the chunks (and sets `overflow` on queue overflow).
__attribute__((always_inline)) inline uint scan_cuts(uint kind, device const uchar* cls, device const uint* tm, threadgroup const uint* sets,
                      uint pos, uint end, uint par, uint chunk, device uint4* uq, device atomic_uint* ctl,
                      uint unit_cap, bool emit, thread bool& overflow, thread GpuFuel& gf) {
    uint entry = ENTRY_STMTS + kind;
    uint cs = pos, p = pos, cuts = 0;
    bool prev_op = false, in_pattern = true;
    while (p < end) {
        if (!fuel_take(gf)) return cuts;
        uint c = cls[p];
        uint pn;
        bool cut = false;
        if (kind == 0) {
            if (is_open_c(c)) {
                pn = tm[p] + 1;
                if (c == C_LBRACE) cut = in_set(sets, SETID_STMT_AFTER_BRACE, cls_at(cls, pn, end));
            } else {
                pn = p + glue(c);
                cut = (c == C_SEMI);
            }
        } else if (kind == 2 && in_pattern) {
            // pattern and guard: nothing in them can contain a depth-0 `=>`
            if (c == C_FATARROW) {
                pn = p + 2;
                uint b = pn;
                if (cls_at(cls, b, end) == C_LBRACE) {
                    uint after = tm[b] + 1;
                    uint ca = cls_at(cls, after, end);
                    if (ca == C_DOT || ca == C_QUESTION) { in_pattern = false; prev_op = false; }
                    else {
                        pn = (ca == C_COMMA) ? after + 1 : after;
                        cut = true;
                    }
                } else { in_pattern = false; prev_op = false; }
            } else pn = is_open_c(c) ? tm[p] + 1 : p + glue(c);
        } else {
            if (c == C_COMMA) { pn = p + 1; cut = true; prev_op = false; if (kind == 2) in_pattern = true; }
            else if (kind == 2 && c == C_FATARROW) return SPLIT_ABORT;   // previous body had no comma
            else pn = scan_expr_item(cls, tm, sets, p, end, prev_op, gf);
        }
        p = pn;
        if (cut && p < end && p - cs >= chunk) {
            cuts++;
            if (emit) { if (!queue_chunk(uq, ctl, unit_cap, cs, p, par, entry)) { overflow = true; return cuts; } }
            cs = p;
        }
    }
    if (cuts != 0 && emit) { if (!queue_chunk(uq, ctl, unit_cap, cs, end, par, entry)) overflow = true; }
    return cuts;
}

// The rest of an `if` chain starting at the `else` at pos: returns the end of the chain, or `pos` if it cannot be
// found for sure (a condition containing a block-like token could hide the block's `{`). With `emit`, queues the
// branches (each starts at `else`) as chunks of about `chunk` tokens.
__attribute__((always_inline)) inline uint scan_else_chain(device const uchar* cls, device const uint* tm, threadgroup const uint* sets, uint pos,
                            uint end, uint par, uint chunk, device uint4* uq, device atomic_uint* ctl, uint unit_cap,
                            bool emit, thread bool& overflow, thread uint& cuts, thread GpuFuel& gf) {
    uint p = pos, cs = pos;
    cuts = 0;
    while (cls_at(cls, p, end) == C_KW_ELSE) {
        if (!fuel_take(gf)) return pos;
        uint q = p + 1;
        if (cls_at(cls, q, end) == C_KW_IF) {
            q++;
            // condition: up to the first depth-0 `{` after an operand (`let <pat> =` skips its pattern up to `=`,
            // and a `{..}` after a non-operand like `&& {..}` or `mac! {..}` is part of the condition)
            uint prev = C_KW_IF;
            for (;;) {
                if (!fuel_take(gf)) return pos;
                uint c = cls_at(cls, q, end);
                if (c == C_KW_LET) {
                    q++;
                    for (;;) {
                        if (!fuel_take(gf)) return pos;
                        uint pc = cls_at(cls, q, end);
                        if (pc == C_EQ) { prev = C_EQ; q++; break; }
                        if (pc == C_EOF || pc == C_SEMI || pc == C_KW_ELSE || is_close_c(pc)) return pos;
                        if (is_open_c(pc)) {
                            uint m = tm[q];
                            if (m >= end || m <= q) return pos;
                            q = m + 1;
                        } else {
                            q += glue(pc);
                        }
                    }
                    continue;
                }
                if (c == C_LBRACE) {
                    if (prev == C_KW_IF || prev == C_BANG || prev == C_AMP || prev == C_PIPE || prev == C_EQ) {
                        uint m = tm[q];
                        if (m >= end || m <= q) return pos;
                        if (cls_at(cls, m + 1, end) != C_KW_ELSE) {
                            prev = C_RPAREN;
                            q = m + 1;
                            continue;
                        }
                    }
                    break;
                }
                if (c == C_EOF || c == C_SEMI || is_close_c(c) || c == C_KW_UNSAFE || c == C_KW_CONST || c == C_KW_ASYNC ||
                    c == C_KW_TRY || c == C_KW_MATCH || c == C_KW_LOOP || c == C_KW_WHILE || c == C_KW_FOR ||
                    c == C_KW_IF || c == C_LIFETIME || c == C_KW_GEN)
                    return pos;
                if (is_open_c(c)) {
                    uint m = tm[q];
                    if (m >= end || m <= q) return pos;
                    prev = C_RPAREN;
                    q = m + 1;
                } else {
                    prev = c;
                    q += glue(c);
                }
            }
        } else if (cls_at(cls, q, end) != C_LBRACE) return pos;
        uint m = tm[q];
        if (m >= end || m <= q) return pos;
        uint after = m + 1;                           // end of this branch
        bool more = cls_at(cls, after, end) == C_KW_ELSE;
        if (more && after - cs >= chunk) {
            cuts++;
            if (emit && !queue_chunk(uq, ctl, unit_cap, cs, after, par, ENTRY_ELSE)) { overflow = true; return pos; }
            cs = after;
        }
        p = after;
    }
    if (cuts != 0 && emit && !queue_chunk(uq, ctl, unit_cap, cs, p, par, ENTRY_ELSE)) overflow = true;
    return p;
}
