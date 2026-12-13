// Fragment recognizers, part 2: visibility, meta, patterns, statements, items and the dispatch. A line-by-line
// mirror of src/frag/{item,mod}.rs.

// ---- visibility, meta, patterns, statements, items ----

inline bool can_begin_pat(thread const Rec& r, uint i) {
    uint k = rk(r, i);
    uint a = i < r.end ? r.aux[i] : 0u;
    if (k == K_IDENT) {
        return !reserved_sym(a) || a == SYM_BOX || a == SYM_REF || a == SYM_MUT || a == SYM_TRUE || a == SYM_FALSE ||
               a == SYM_SELF_LOWER || a == SYM_SELF_UPPER || a == SYM_CRATE || a == SYM_SUPER || a == SYM_CONST || a == SYM_UNDERSCORE;
    }
    if (k == K_OPEN_PAREN || k == K_OPEN_BRACKET) return true;
    if (k == K_PUNCT) return a == '-' || a == '&' || a == '<' || a == '|' || a == '!' || rp2(r, i, '.', '.') || rp2(r, i, ':', ':');
    return is_lit_k(k);
}

inline bool is_item_kw(uint a) {
    return a == SYM_FN || a == SYM_STRUCT || a == SYM_ENUM || a == SYM_TRAIT || a == SYM_IMPL || a == SYM_MOD || a == SYM_USE ||
           a == SYM_CONST || a == SYM_STATIC || a == SYM_TYPE || a == SYM_EXTERN || a == SYM_UNSAFE || a == SYM_ASYNC || a == SYM_MACRO;
}

inline bool can_begin_item(thread const Rec& r, uint i) {
    if (rp(r, i, '#')) return true;
    if (rk(r, i) != K_IDENT) return rp2(r, i, ':', ':');
    uint a = r.aux[i];
    return !reserved_sym(a) || is_item_kw(a) || a == SYM_PUB || a == SYM_CRATE || a == SYM_SELF_LOWER || a == SYM_SUPER;
}

__attribute__((noinline)) uint skip_vis(thread const Rec& r, uint i) {
    // An empty `vis` fragment another macro passed on (`VF_EMPTY_GROUP`).
    if (rk(r, i) == K_OPEN_PAREN && (r.flags[i] & F_INVIS) != 0 && rk(r, i + 1) == K_CLOSE_PAREN &&
        (r.flags[i + 1] & F_INVIS) != 0)
        return i + 2;
    if (!rkw(r, i, SYM_PUB)) return i;
    if (rk(r, i + 1) == K_OPEN_PAREN) {
        uint c = rge(r, i + 1);
        if (c < r.end) {
            uint n = c - (i + 1) - 1;
            bool restricted = (n == 1 && (rkw(r, i + 2, SYM_CRATE) || rkw(r, i + 2, SYM_SELF_LOWER) || rkw(r, i + 2, SYM_SUPER))) ||
                              (n >= 2 && rkw(r, i + 2, SYM_IN));
            if (restricted) return c + 1;
        }
    }
    return i + 1;
}

__attribute__((noinline)) uint skip_meta(thread const Rec& r, uint i) {
    if (rkw(r, i, SYM_UNSAFE) && rk(r, i + 1) == K_OPEN_PAREN) return after_group(r, i + 1);
    if (rp2(r, i, ':', ':')) i += 2;
    while (true) {
        if (!rident(r, i)) return NONE;
        i += 1;
        if (rp2(r, i, ':', ':')) i += 2; else break;
    }
    if (ropen(r, i)) return after_group(r, i);
    if (rp(r, i, '=') && !rjoint(r, i)) return skip_expr(r, i + 1);
    return i;
}

__attribute__((noinline)) uint skip_pat(thread const Rec& r, uint start, bool top_or) {
    if (!can_begin_pat(r, start)) return NONE;
    uint i = start;
    while (i < r.end) {
        if (rp(r, i, ',') || rp2(r, i, '=', '>') || rkw(r, i, SYM_IF) || rkw(r, i, SYM_IN) || is_close_k(rk(r, i))) break;
        if (rp(r, i, '=') && !(i > start && rp(r, i - 1, '.') && rjoint(r, i - 1))) break;
        if (!top_or && rp(r, i, '|')) break;
        if (ropen(r, i)) {
            uint g = after_group(r, i);
            if (g == NONE) return NONE;
            i = g;
        } else if (rp(r, i, '<')) {
            uint a = skip_angle(r, i);
            if (a == NONE) return NONE;
            i = a;
        } else {
            i += 1;
        }
    }
    return i;
}

__attribute__((noinline)) uint skip_attrs(thread const Rec& r, uint i) {
    while (rp(r, i, '#')) {
        uint j = i + 1;
        if (rp(r, j, '!')) j += 1;
        if (rk(r, j) != K_OPEN_BRACKET) break;
        uint g = after_group(r, j);
        if (g == NONE) break;
        i = g;
    }
    return i;
}

inline bool item_ahead(thread const Rec& r, uint i) {
    if (!rident(r, i)) return false;
    uint a = r.aux[i];
    switch (a) {
        case SYM_FN: case SYM_STRUCT: case SYM_ENUM: case SYM_TRAIT: case SYM_IMPL: case SYM_MOD: case SYM_USE: case SYM_STATIC:
        case SYM_TYPE: case SYM_MACRO: case SYM_EXTERN:
            return true;
        case SYM_CONST:
            return !(rk(r, i + 1) == K_OPEN_BRACE || rkw(r, i + 1, SYM_MOVE) || rp(r, i + 1, '|') || rp2(r, i + 1, '|', '|')) || rkw(r, i + 1, SYM_FN);
        case SYM_UNSAFE:
            return rkw(r, i + 1, SYM_FN) || rkw(r, i + 1, SYM_IMPL) || rkw(r, i + 1, SYM_TRAIT) || rkw(r, i + 1, SYM_EXTERN);
        case SYM_ASYNC:
            return rkw(r, i + 1, SYM_FN) || (rkw(r, i + 1, SYM_UNSAFE) && rkw(r, i + 2, SYM_FN));
        case SYM_MACRO_RULES:
            return rp(r, i + 1, '!');
        case SYM_UNION: case SYM_AUTO: case SYM_DEFAULT: case SYM_SAFE:
            return rident(r, i + 1) && !rp(r, i + 1, '!');
        default:
            return false;
    }
}

__attribute__((noinline)) uint skip_item(thread const Rec& r, uint start) {
    uint i = skip_attrs(r, start);
    i = skip_vis(r, i);
    uint head = i;
    if (!rident(r, head)) return NONE;
    uint j = head;
    if (rp2(r, j, ':', ':')) j += 2;
    while (rident(r, j) && rp2(r, j + 1, ':', ':')) j += 3;
    if (rident(r, j) && rp(r, j + 1, '!') && ropen(r, j + 2) && !rkw(r, j, SYM_MACRO_RULES)) {
        uint g = after_group(r, j + 2);
        if (g == NONE) return NONE;
        return (rk(r, j + 2) == K_OPEN_BRACE || !rp(r, g, ';')) ? g : g + 1;
    }
    uint k = head;
    while (true) {
        if (!rident(r, k)) return NONE;
        uint a = r.aux[k];
        if (a == SYM_UNSAFE || a == SYM_ASYNC || a == SYM_SAFE || a == SYM_AUTO || a == SYM_DEFAULT || a == SYM_PUB) {
            k += 1;
        } else if (a == SYM_CONST && (rkw(r, k + 1, SYM_FN) || rkw(r, k + 1, SYM_UNSAFE) || rkw(r, k + 1, SYM_ASYNC) ||
                                      rkw(r, k + 1, SYM_EXTERN) || rkw(r, k + 1, SYM_IMPL) || rkw(r, k + 1, SYM_TRAIT))) {
            k += 1;
        } else if (a == SYM_EXTERN && (rk(r, k + 1) == K_LIT_STR || rkw(r, k + 1, SYM_FN) || rkw(r, k + 1, SYM_UNSAFE))) {
            k += 1;
            if (rk(r, k) == K_LIT_STR) k += 1;
            if (rk(r, k) == K_OPEN_BRACE) break;  // `extern "C" { .. }`: an extern block
        } else {
            break;
        }
    }
    bool semi_only = rkw(r, k, SYM_USE) || rkw(r, k, SYM_TYPE) || rkw(r, k, SYM_STATIC) || rkw(r, k, SYM_CONST) ||
                     (rkw(r, k, SYM_EXTERN) && rkw(r, k + 1, SYM_CRATE));
    i = k;
    while (i < r.end) {
        if (is_close_k(rk(r, i))) break;
        if (rp(r, i, ';')) return i + 1;
        if (ropen(r, i)) {
            uint g = after_group(r, i);
            if (g == NONE) return NONE;
            if (!semi_only && rk(r, i) == K_OPEN_BRACE) return g;
            i = g;
        } else if (!semi_only && rp(r, i, '<')) {
            uint a = skip_angle(r, i);
            if (a == NONE) return NONE;
            i = a;
        } else {
            i += 1;
        }
    }
    return i;
}

__attribute__((noinline)) uint skip_stmt(thread const Rec& r, uint start) {
    // The empty statement.
    if (rp(r, start, ';')) return start + 1;
    uint i = skip_attrs(r, start);
    uint after_vis = skip_vis(r, i);
    if (rkw(r, after_vis, SYM_LET)) {
        uint j = after_vis;
        while (j < r.end && !rp(r, j, ';') && !is_close_k(rk(r, j))) {
            if (ropen(r, j)) {
                uint g = after_group(r, j);
                if (g == NONE) return NONE;
                j = g;
            } else {
                j += 1;
            }
        }
        return j;
    }
    if (item_ahead(r, after_vis) || rkw(r, i, SYM_PUB)) return skip_item(r, start);
    return skip_expr(r, i);
}

// A `guard` fragment: `if` and a match guard's condition, to a depth-0 `=>`, `,` or `;` or the end.
inline uint skip_guard(thread const Rec& r, uint i) {
    uint j = i + 1;
    while (j < r.end && !rp(r, j, ',') && !rp(r, j, ';') && !rp2(r, j, '=', '>') && !is_close_k(rk(r, j))) {
        if (ropen(r, j)) {
            uint g = after_group(r, j);
            if (g == NONE) return NONE;
            j = g;
        } else {
            j += 1;
        }
    }
    return j == i + 1 ? NONE : j;
}

// ---- dispatch ----

inline bool may_begin(uint fk, thread const Rec& r, uint i) {
    uint k = rk(r, i);
    uint a = i < r.end ? r.aux[i] : 0u;
    switch (fk) {
        case FK_IDENT: return k == K_IDENT && a != SYM_UNDERSCORE;
        case FK_LIFETIME: return k == K_LIFETIME;
        case FK_TT: return i < r.end && !is_close_k(k);
        case FK_BLOCK: return k == K_OPEN_BRACE;
        case FK_LITERAL:
            return rlit(r, i) ||
                   (rp(r, i, '-') && (rlit(r, i + 1) || (i + 1 < r.end && rk(r, i + 1) == K_IDENT &&
                                                          (r.aux[i + 1] == SYM_TRUE || r.aux[i + 1] == SYM_FALSE)))) ||
                   (k == K_IDENT && (a == SYM_TRUE || a == SYM_FALSE)) ||
                   // An interpolated fragment only when its first token can begin a literal (CPU twin: frag/mod.rs).
                   (k == K_OPEN_PAREN && (r.flags[i] & F_INVIS) != 0 &&
                    (rlit(r, i + 1) || rp(r, i + 1, '-') ||
                     (i + 1 < r.end && rk(r, i + 1) == K_IDENT &&
                      (r.aux[i + 1] == SYM_TRUE || r.aux[i + 1] == SYM_FALSE)) ||
                     (i + 1 < r.end && rk(r, i + 1) == K_OPEN_PAREN && (r.flags[i + 1] & F_INVIS) != 0)));
        case FK_VIS: return k == K_IDENT || rp(r, i, ',') || can_begin_type(r, i);
        case FK_META: return k == K_IDENT || rp2(r, i, ':', ':');
        case FK_PATH: return k == K_IDENT || rp2(r, i, ':', ':') || rp(r, i, '<');
        case FK_TY: return can_begin_type(r, i);
        case FK_PAT: case FK_PAT_PARAM: return can_begin_pat(r, i);
        case FK_EXPR: case FK_EXPR_2021: return can_begin_expr(r, i);
        case FK_STMT: return can_begin_expr(r, i) || can_begin_item(r, i) || rp(r, i, ';');
        case FK_ITEM: return can_begin_item(r, i);
        case FK_GUARD: return rkw(r, i, SYM_IF);
        default: return false;
    }
}

inline uint recognize(uint fk, thread const Rec& r, uint i) {
    if (i >= r.end) return fk == FK_VIS ? i : NONE;
    switch (fk) {
        case FK_IDENT: case FK_LIFETIME: return i + 1;
        case FK_TT:
            if (ropen(r, i)) return after_group(r, i);
            return i + glue_len(r, i, r.end);
        case FK_BLOCK: return after_group(r, i);
        case FK_LITERAL:
            if (ropen(r, i)) return after_group(r, i);
            if (rp(r, i, '-')) return i + 2;
            return i + 1;
        case FK_VIS: return skip_vis(r, i);
        case FK_META: return skip_meta(r, i);
        case FK_PATH: return skip_path_(r, i);
        case FK_TY: return skip_ty_(r, i);
        case FK_PAT: return skip_pat(r, i, true);
        case FK_PAT_PARAM: return skip_pat(r, i, false);
        case FK_EXPR: case FK_EXPR_2021: return skip_expr(r, i);
        case FK_STMT: return skip_stmt(r, i);
        case FK_ITEM: return skip_item(r, i);
        case FK_GUARD: return skip_guard(r, i);
        default: return NONE;
    }
}
