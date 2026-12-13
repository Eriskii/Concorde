// Fragment recognizers, part 1: types, paths, bounds, expressions. A line-by-line mirror of src/frag/{ty,expr}.rs.
// `NONE` = no such fragment. No recursion on the GPU: types are one loop (`ty_machine`).

#define FRAG_DEPTH 6

inline bool reserved_sym(uint s) { return s < SYM_UNDERSCORE; }

inline bool can_begin_type(thread const Rec& r, uint i) {
    uint k = rk(r, i);
    uint a = i < r.end ? r.aux[i] : 0u;
    if (k == K_IDENT) {
        return !reserved_sym(a) || a == SYM_FOR || a == SYM_IMPL || a == SYM_FN || a == SYM_UNSAFE || a == SYM_EXTERN ||
               a == SYM_TYPEOF || a == SYM_DYN || a == SYM_SELF_LOWER || a == SYM_SELF_UPPER || a == SYM_SUPER || a == SYM_CRATE;
    }
    if (k == K_OPEN_PAREN || k == K_OPEN_BRACKET || k == K_LIFETIME) return true;
    if (k == K_PUNCT) return a == '!' || a == '*' || a == '&' || a == '?' || a == '<' || rp2(r, i, ':', ':');
    return false;
}

__attribute__((noinline)) uint skip_angle(thread const Rec& r, uint i) {
    uint depth = 0;
    while (i < r.end) {
        if (rp(r, i, '<')) {
            depth += 1;
        } else if (rp2(r, i, '-', '>')) {
            i += 1;
        } else if (rp(r, i, '>')) {
            depth -= 1;
            if (depth == 0) return i + 1;
        } else if (ropen(r, i)) {
            uint c = rge(r, i);
            if (c >= r.end) return NONE;
            i = c;
        }
        i += 1;
    }
    return NONE;
}

inline bool starts_bound(thread const Rec& r, uint i) {
    return rlifetime(r, i) || rident(r, i) || rp(r, i, '?') || rp(r, i, '~') || rp(r, i, '!') || rp2(r, i, ':', ':') ||
           ropen(r, i) || rp(r, i, '<');
}

#define M_TYPE_ 0u
#define M_PATH_ 1u
#define M_BOUND_ 2u
#define M_RET_ 3u

// Types, paths and bound lists as one loop (see src/frag/ty.rs, `machine`).
__attribute__((noinline)) uint ty_machine(thread const Rec& r, uint i, uint mode) {
    uint sp = 0;
    while (true) {
        if (mode == M_TYPE_) {
            while (true) {
                if (i >= r.end) return NONE;
                if (rp(r, i, '&')) {
                    i += 1;
                    if (rlifetime(r, i)) i += 1;
                    if (rkw(r, i, SYM_MUT)) i += 1;
                } else if (rp(r, i, '*')) {
                    if (!(rkw(r, i + 1, SYM_CONST) || rkw(r, i + 1, SYM_MUT))) return NONE;
                    i += 2;
                } else if (rkw(r, i, SYM_FOR) && rp(r, i + 1, '<')) {
                    uint a = skip_angle(r, i + 1);
                    if (a == NONE) return NONE;
                    i = a;
                } else if (rkw(r, i, SYM_UNSAFE)) {
                    i += 1;
                } else if (rkw(r, i, SYM_EXTERN)) {
                    i += 1;
                    if (rk(r, i) == K_LIT_STR) i += 1;
                } else {
                    break;
                }
            }
            if (rkw(r, i, SYM_DYN) || rkw(r, i, SYM_IMPL)) {
                if (sp >= FRAG_DEPTH) return NONE;
                sp += 1;
                i += 1;
                mode = M_BOUND_;
            } else if (rkw(r, i, SYM_FN)) {
                i += 1;
                if (rk(r, i) != K_OPEN_PAREN) return NONE;
                uint g = after_group(r, i);
                if (g == NONE) return NONE;
                i = g;
                if (rp2(r, i, '-', '>')) {
                    i += 2;
                } else {
                    mode = M_RET_;
                }
            } else if (rp(r, i, '!') || rkw(r, i, SYM_UNDERSCORE)) {
                i += 1;
                mode = M_RET_;
            } else if (rkw(r, i, SYM_TYPEOF)) {
                if (!ropen(r, i + 1)) return NONE;
                uint g = after_group(r, i + 1);
                if (g == NONE) return NONE;
                i = g;
                mode = M_RET_;
            } else if (rk(r, i) == K_OPEN_PAREN || rk(r, i) == K_OPEN_BRACKET) {
                uint g = after_group(r, i);
                if (g == NONE) return NONE;
                i = g;
                mode = M_RET_;
            } else {
                mode = M_PATH_;
            }
        } else if (mode == M_PATH_) {
            if (rp(r, i, '<')) {
                uint a = skip_angle(r, i);
                if (a == NONE || !rp2(r, a, ':', ':')) return NONE;
                i = a + 2;
            } else if (rp2(r, i, ':', ':')) {
                i += 2;
            }
            mode = M_RET_;
            while (true) {
                if (!rident(r, i)) return NONE;
                i += 1;
                if (rp2(r, i, ':', ':') && rp(r, i + 2, '<')) i += 2;
                if (rp(r, i, '<')) {
                    uint a = skip_angle(r, i);
                    if (a == NONE) return NONE;
                    i = a;
                } else if (rk(r, i) == K_OPEN_PAREN) {
                    uint g = after_group(r, i);
                    if (g == NONE) return NONE;
                    i = g;
                    if (rp2(r, i, '-', '>')) {
                        i += 2;
                        mode = M_TYPE_;
                        break;
                    }
                }
                if (rp2(r, i, ':', ':') && (rident(r, i + 2) || rp(r, i + 2, '<'))) {
                    i += 2;
                    continue;
                }
                break;
            }
            if (mode == M_RET_ && rp(r, i, '!') && ropen(r, i + 1)) {
                uint g = after_group(r, i + 1);
                if (g == NONE) return NONE;
                i = g;
            }
        } else if (mode == M_BOUND_) {
            if (rlifetime(r, i)) {
                i += 1;
                mode = M_RET_;
            } else if (rkw(r, i, SYM_USE) && rp(r, i + 1, '<')) {
                uint a = skip_angle(r, i + 1);
                if (a == NONE) return NONE;
                i = a;
                mode = M_RET_;
            } else {
                if (rp(r, i, '?') || rp(r, i, '!')) i += 1;
                if (rp(r, i, '~') && rkw(r, i + 1, SYM_CONST)) {
                    i += 2;
                } else if (rk(r, i) == K_OPEN_BRACKET && rkw(r, i + 1, SYM_CONST)) {
                    uint g = after_group(r, i);
                    if (g == NONE) return NONE;
                    i = g;
                } else if (rkw(r, i, SYM_CONST) || rkw(r, i, SYM_ASYNC)) {
                    i += 1;
                }
                if (rkw(r, i, SYM_FOR) && rp(r, i + 1, '<')) {
                    uint a = skip_angle(r, i + 1);
                    if (a == NONE) return NONE;
                    i = a;
                }
                if (rk(r, i) == K_OPEN_PAREN) {
                    uint g = after_group(r, i);
                    if (g == NONE) return NONE;
                    i = g;
                    mode = M_RET_;
                } else {
                    mode = M_PATH_;
                }
            }
        } else {
            if (sp == 0) return i;
            if (rp(r, i, '+') && starts_bound(r, i + 1)) {
                i += 1;
                mode = M_BOUND_;
            } else {
                sp -= 1;
            }
        }
    }
}

inline uint skip_ty_(thread const Rec& r, uint i) { return ty_machine(r, i, M_TYPE_); }
inline uint skip_path_(thread const Rec& r, uint i) { return ty_machine(r, i, M_PATH_); }

// ---- expressions ----

inline bool can_begin_expr(thread const Rec& r, uint i) {
    uint k = rk(r, i);
    uint a = i < r.end ? r.aux[i] : 0u;
    if (k == K_IDENT) {
        if (!reserved_sym(a)) return true;
        switch (a) {
            case SYM_ASYNC: case SYM_DO: case SYM_BOX: case SYM_BREAK: case SYM_CONST: case SYM_CONTINUE: case SYM_FALSE:
            case SYM_FOR: case SYM_GEN: case SYM_IF: case SYM_LET: case SYM_LOOP: case SYM_MATCH: case SYM_MOVE:
            case SYM_RETURN: case SYM_TRUE: case SYM_TRY: case SYM_UNSAFE: case SYM_WHILE: case SYM_YIELD: case SYM_STATIC:
            case SYM_BECOME: case SYM_SELF_LOWER: case SYM_SELF_UPPER: case SYM_SUPER: case SYM_CRATE: case SYM_MACRO:
                return true;
            default: return false;
        }
    }
    if (k == K_OPEN_PAREN || k == K_OPEN_BRACKET || k == K_OPEN_BRACE || k == K_LIFETIME) return true;
    if (k == K_PUNCT) {
        bool first = a == '!' || a == '-' || a == '*' || a == '|' || a == '&' || a == '<' || a == '.' || a == '#';
        if (a == '.' && !rp2(r, i, '.', '.')) first = false;
        return first || rp2(r, i, ':', ':');
    }
    return is_lit_k(k);
}

inline bool is_term(thread const Rec& r, uint i) { return rp(r, i, ',') || rp(r, i, ';') || rp2(r, i, '=', '>'); }

inline uint closure_ret(thread const Rec& r, uint i) {
    if (rp2(r, i, '-', '>')) return skip_ty_(r, i + 2);
    return i;
}

__attribute__((noinline)) uint closure_params(thread const Rec& r, uint i) {
    i += 1;
    while (i < r.end) {
        if (rp(r, i, '|')) return closure_ret(r, i + 1);
        if (rp(r, i, '<')) {
            uint a = skip_angle(r, i);
            if (a == NONE) return NONE;
            i = a;
        } else if (ropen(r, i)) {
            uint g = after_group(r, i);
            if (g == NONE) return NONE;
            i = g;
        } else {
            i += 1;
        }
    }
    return NONE;
}

// A literal, a lifetime, a name or keyword other than `as`, `else` and `in`, or an interpolated fragment (an invisible
// group, never a call's parentheses): right after a complete operand, it starts another one, which ends the expression
// (`frag::expr::starts_operand`).
inline bool starts_operand(thread const Rec& r, uint i) {
    uint k = rk(r, i);
    if (k == K_LIFETIME) return true;
    if (k == K_OPEN_PAREN) return (r.flags[i] & F_INVIS) != 0;
    if (k == K_IDENT) {
        uint a = r.aux[i];
        return (r.flags[i] & F_RAW) != 0 || !(a == SYM_AS || a == SYM_ELSE || a == SYM_IN);
    }
    return is_lit_k(k);
}

__attribute__((noinline)) uint skip_expr(thread const Rec& r, uint start) {
    if (!can_begin_expr(r, start)) return NONE;
    uint i = start;
    bool prefix = true;
    // `if` / `while` / `match` / `for` heads whose block is still to come (`frag::expr::skip_expr`).
    uint heads = 0;
    // The complete operand before `i` ended with a group or a literal: a `{` cannot continue it.
    bool closed = false;
    while (i < r.end) {
        bool next_brace = rk(r, i) == K_OPEN_BRACE && closed;
        // `continue 'a`: the label is the `continue`'s.
        bool label = rlifetime(r, i) && i > start && rkw(r, i - 1, SYM_CONTINUE);
        if (is_term(r, i) || (!prefix && heads == 0 && ((starts_operand(r, i) && !label) || next_brace))) break;
        uint k = r.kind[i];
        closed = false;
        if (prefix && rp(r, i, '#') && rk(r, i + 1) == K_OPEN_BRACKET) {
            // An outer attribute before an operand: the operand is still to come.
            uint g = after_group(r, i + 1);
            if (g == NONE) return NONE;
            i = g;
        } else if (prefix && i > start && rp(r, i - 1, '&') && rk(r, i) == K_IDENT && (r.flags[i] & F_RAW) == 0 &&
                   r.aux[i] == SYM_RAW && (rkw(r, i + 1, SYM_CONST) || rkw(r, i + 1, SYM_MUT))) {
            // `&raw const x`, `&raw mut x`.
            i += 2;
        } else if (prefix && rkw(r, i, SYM_DO) && rk(r, i + 1) == K_IDENT) {
            // `do yeet x`.
            i += 2;
        } else if (is_open_k(k)) {
            uint g = after_group(r, i);
            if (g == NONE) return NONE;
            if (k == K_OPEN_BRACE && heads > 0) heads -= 1;
            i = g;
            prefix = false;
            closed = true;
        } else if (is_close_k(k)) {
            break;
        } else if (rp(r, i, '<') && prefix) {
            uint a = skip_angle(r, i);
            if (a == NONE) return NONE;
            i = a;
            prefix = false;
        } else if (rp2(r, i, ':', ':') && rp(r, i + 2, '<')) {
            uint a = skip_angle(r, i + 2);
            if (a == NONE) return NONE;
            i = a;
            prefix = false;
        } else if (rkw(r, i, SYM_AS)) {
            uint t = skip_ty_(r, i + 1);
            if (t == NONE) return NONE;
            i = t;
            prefix = false;
        } else if (rkw(r, i, SYM_FOR) && rp(r, i + 1, '<')) {
            uint a = skip_angle(r, i + 1);
            if (a == NONE) return NONE;
            i = a;
        } else if (rp(r, i, '|') && prefix) {
            uint j = closure_params(r, i);
            if (j == NONE) return NONE;
            i = j;
            prefix = true;
        } else if (rp2(r, i, '|', '|')) {
            i += 2;
            if (prefix) {
                i = closure_ret(r, i);
                if (i == NONE) return NONE;
            }
            prefix = true;
        } else if (rkw(r, i, SYM_MOVE) || rkw(r, i, SYM_STATIC) || rkw(r, i, SYM_ASYNC) || rkw(r, i, SYM_CONST) || rkw(r, i, SYM_UNSAFE)) {
            i += 1;
        } else if (k == K_PUNCT) {
            // A glued operator is one step: the second `<` of `a << b` does not open a qualified path.
            uint c = r.aux[i] & 255u;
            i += glue_len(r, i, r.end);
            prefix = c != '?';
        } else if (rkw(r, i, SYM_IF) || rkw(r, i, SYM_WHILE) || rkw(r, i, SYM_MATCH) || rkw(r, i, SYM_FOR)) {
            heads += 1;
            i += 1;
            prefix = true;
        } else {
            // A keyword that takes an operand leaves the expression expecting one; a label changes nothing.
            if (k == K_IDENT) {
                uint a = r.aux[i];
                prefix = (r.flags[i] & F_RAW) == 0 && reserved_sym(a) &&
                         !(a == SYM_TRUE || a == SYM_FALSE || a == SYM_SELF_LOWER || a == SYM_SELF_UPPER || a == SYM_CRATE ||
                           a == SYM_SUPER || a == SYM_AWAIT || a == SYM_CONTINUE);
            } else if (k != K_LIFETIME) {
                prefix = false;
            }
            closed = is_lit_k(k);
            i += 1;
        }
    }
    return i;
}

