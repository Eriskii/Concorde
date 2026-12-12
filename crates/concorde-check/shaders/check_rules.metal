// T4 item rules on the GPU: the item kinds other than fields and patterns (one thread per live item).
// Mirrors gpu/rules.rs and gpu/rules_pat.rs function by function (same names, same order of tests); the twin test
// compares every record. Loops: variable chains (FUEL_CHAIN), child walks (FUEL_KIDS), parent walks (FUEL_UP),
// reference peeling (FUEL_PEEL), autoderef (11 steps), field lists (bounded by the CSR row).

// ---- rules (gpu/rules.rs) ---------------------------------------------------------------------------------------------

inline bool is_unsize_adt(thread Rx& r, uint from, uint to) {
    uint4 ef = ent(r.c, from), et = ent(r.c, to);
    if (ef.x != TK_ADT || et.x != TK_ADT || ef.y != et.y) return false;
    if (list_len(r.c, ef.z) == 0u || list_len(r.c, et.z) == 0u) return false;
    uint sx = shallow(r, elem(r.c, ef.z, 0u)), sy = shallow(r, elem(r.c, et.z, 0u));
    return kind_of(r.c, sy) == TK_DYN && kind_of(r.c, sx) != TK_DYN;
}

void fire_coerce(thread Rx& r, Item p, device uint* o) {
    uint from = shallow(r, p.a);
    if (is_infer(r, from)) {
        if (r.phase >= 1u) {
            o_eq(o, p.a, p.b);
            o_done(o);
            return;
        }
        uint to = shallow(r, p.b);
        uint cls = ent(r.c, from).z;
        bool lit = cls == 1u || cls == 2u;
        if (lit && is_unresolved_var(r, to)) {
            o_eq(o, p.a, p.b);
            o_done(o);
            return;
        }
        uint k = kind_of(r.c, to);
        if (!is_infer(r, to) && lit && !(k == TK_REF || k == TK_REF_MUT || k == TK_ADT)) {
            o_eq(o, p.a, p.b);
            o_done(o);
            return;
        }
        if (!is_infer(r, to) && (k == TK_INT || k == TK_UINT || k == TK_FLOAT || k == TK_BOOL || k == TK_CHAR ||
                                 k == TK_TUPLE || k == TK_ARRAY || k == TK_SLICE || k == TK_STR)) {
            o_eq(o, p.a, p.b);
            o_done(o);
            return;
        }
        o_wait(o);
        return;
    }
    o_flag(o, ST_COERCE_TO);
    uint to = shallow(r, p.b);
    uint fk = kind_of(r.c, from), tk = kind_of(r.c, to);
    if (fk == TK_NEVER) {
        if (is_unresolved_var(r, to)) {
            o_cpu(o);
            return;
        }
        if (nd(r, p.node, N_KIND) == K_E_BLOCK && !is_infer(r, to) && block_has_tail(r, p.node)) o_flag(o, ST_NEVER_TO);
        o_adj(o, p.node, ADJ_NEVER_TO_ANY);
        o_done(o);
        return;
    }
    if (tk == TK_INFER) {
        bool may_coerce = is_ref(fk) || fk == TK_PTR_CONST || fk == TK_PTR_MUT || fk == TK_FN_DEF || fk == TK_CLOSURE ||
                          (fk == TK_ADT && ent(r.c, from).y == r.boxed);
        if (p.c == 1u && r.phase == 0u && may_coerce) {
            o_wait(o);
            return;
        }
        o_eq(o, from, to);
        o_done(o);
        return;
    }
    if (is_ref(fk) && is_ref(tk)) {
        uint a = ent(r.c, from).y, b = ent(r.c, to).y;
        uint borrow = tk == TK_REF_MUT ? ADJ_BORROW_MUT : ADJ_BORROW;
        uint sa = shallow(r, a), sb = shallow(r, b);
        uint kb = kind_of(r.c, sb);
        if (is_infer(r, sa) && (kb == TK_DYN || kb == TK_SLICE) && r.phase == 0u) {
            o_wait(o);
            return;
        }
        bool arr_slice = kind_of(r.c, sa) == TK_ARRAY && kb == TK_SLICE;
        if (heads_compatible(r, sa, sb) && !arr_slice) {
            o_eq(o, a, b);
            o_adj(o, p.node, ADJ_DEREF);
            o_adj(o, p.node, borrow);
            o_done(o);
            return;
        }
        if (arr_slice) {
            o_eq(o, ent(r.c, sa).y, ent(r.c, sb).y);
            o_adj(o, p.node, ADJ_DEREF);
            o_adj(o, p.node, borrow);
            o_adj(o, p.node, ADJ_UNSIZE);
            o_done(o);
            return;
        }
        o_cpu(o);
        return;
    }
    if ((is_ref(fk) && (tk == TK_PTR_CONST || tk == TK_PTR_MUT)) || (fk == TK_PTR_MUT && tk == TK_PTR_CONST)) {
        o_eq(o, ent(r.c, from).y, ent(r.c, to).y);
        o_adj(o, p.node, ADJ_MUT_TO_CONST);
        o_done(o);
        return;
    }
    if ((fk == TK_FN_DEF || fk == TK_CLOSURE) && tk == TK_FN_PTR) {
        o_cpu(o);
        return;
    }
    if (fk == TK_ADT && tk == TK_ADT && is_unsize_adt(r, from, to)) {
        uint x = elem(r.c, ent(r.c, from).z, 0u);
        if (kind_of(r.c, shallow(r, x)) == TK_CLOSURE) {
            o_cpu(o);
            return;
        }
        o_adj(o, p.node, ADJ_UNSIZE);
        o_done(o);
        return;
    }
    o_eq(o, from, to);
    o_done(o);
}

void fire_block(thread Rx& r, Item p, device uint* o) {
    // A coroutine block's value (`a`) is not the node's type: the CPU rule.
    if (p.a != NONE) {
        o_cpu(o);
        return;
    }
    bool unknown = false, diverges = false;
    Kids k = kids_of(r, p.node);
    for (uint s = kids_next(r, k); s != NONE; s = kids_next(r, k)) {
        uint kd = nd(r, s, N_KIND);
        if (kd == K_STMT_SEMI || kd == K_STMT_EXPR) {
            uint sh = shallow(r, ty_at(r, kid0(r, s)));
            if (kind_of(r.c, sh) == TK_NEVER) diverges = true;
            else if (is_infer(r, sh)) unknown = true;
        }
    }
    if (unknown && !diverges && r.phase == 0u) {
        o_wait(o);
        return;
    }
    o_eq(o, ty_at(r, p.node), diverges ? TY_NEVER : TY_UNIT);
    o_done(o);
}

void fire_cast(thread Rx& r, Item p, device uint* o) {
    uint x = kid0(r, p.node);
    bool stripped = false;
    for (uint i = 0u; i < FUEL_UP; i++) {
        uint kd = nd(r, x, N_KIND);
        if (kd == K_E_PAREN || (kd == K_E_UNARY && (nd(r, x, N_FLAGS) & 3u) == U_NEG)) {
            x = kid0(r, x);
        } else {
            stripped = true;
            break;
        }
    }
    if (!stripped) {
        o_cpu(o);
        return;
    }
    uint target = shallow(r, p.a);
    if (nd(r, x, N_KIND) == K_E_LIT) {
        uint sf = shallow(r, ty_at(r, x));
        if (is_infer(r, sf)) {
            uint cls = ent(r.c, sf).z, l = nd(r, x, N_LIT), tk = kind_of(r.c, target);
            if (l == LIT_INT && (tk == TK_INT || tk == TK_UINT) && cls == 1u) o_eq(o, sf, target);
            else if (l == LIT_FLOAT && tk == TK_FLOAT && cls == 2u) o_eq(o, sf, target);
            else if (l == LIT_INT && tk == TK_CHAR && cls == 1u) o_eq(o, sf, TY_UINT0);
        }
    }
    o_done(o);
}

void fire_deref(thread Rx& r, Item p, device uint* o) {
    uint h = head(r, ty_at(r, kid0(r, p.node)));
    if (h == NONE) {
        o_wait(o);
        return;
    }
    uint4 e = ent(r.c, h);
    if (is_ref(e.x) || e.x == TK_PTR_CONST || e.x == TK_PTR_MUT) {
        o_eq(o, ty_at(r, p.node), e.y);
        o_done(o);
        return;
    }
    o_cpu(o);
}

void fire_unop(thread Rx& r, Item p, device uint* o) {
    uint ot = ty_at(r, kid0(r, p.node));
    uint t = ty_at(r, p.node);
    uint sk = scalar_kind(r, ot);
    if (sk >= 1u && sk <= 4u) {
        o_eq(o, t, ot);
        o_done(o);
        return;
    }
    if (head(r, ot) == NONE) {
        o_wait(o);
        return;
    }
    o_cpu(o);
}

void fire_binop(thread Rx& r, Item p, device uint* o) {
    Kids k = kids_of(r, p.node);
    uint k0 = kids_next(r, k), k1 = kids_next(r, k);
    uint l = ty_at(r, k0), rr = ty_at(r, k1);
    uint t = ty_at(r, p.node);
    uint op = nd(r, p.node, N_FLAGS) & F_OP_MASK;
    bool assign = p.kind == PK_ASSIGN_OP;
    uint sl = scalar_kind(r, l), sr = scalar_kind(r, rr);
    bool cmp = op >= B_EQ && op <= B_GE;
    bool shift = op == B_SHL || op == B_SHR;
    bool builtin = false;
    if (sl != 0u && sr != 0u) {
        if (cmp) builtin = true;
        else if (shift) builtin = sl == 1u && sr == 1u;
        else if (op == B_BITAND || op == B_BITOR || op == B_BITXOR) builtin = sl == sr && (sl == 1u || sl == 3u);
        else builtin = sl == sr && (sl == 1u || sl == 2u);
    }
    if (builtin) {
        if (!shift) o_eq(o, l, rr);
        if (!assign) o_eq(o, t, cmp ? TY_BOOL : l);
        o_done(o);
        return;
    }
    if (r.phase < 1u && (is_unresolved_var(r, l) || is_unresolved_var(r, rr))) {
        o_wait(o);
        return;
    }
    if (head(r, l) == NONE) {
        if (r.phase < 1u) {
            o_wait(o);
            return;
        }
        o_eq(o, l, rr);
        if (!assign) o_eq(o, t, cmp ? TY_BOOL : l);
        o_done(o);
        return;
    }
    o_cpu(o);
}

void fire_index(thread Rx& r, Item p, device uint* o) {
    Kids k = kids_of(r, p.node);
    uint k0 = kids_next(r, k), k1 = kids_next(r, k);
    uint bt = ty_at(r, k0), it = ty_at(r, k1);
    uint h = shallow(r, bt);
    if (is_infer(r, h)) {
        if (r.phase < 2u) o_wait(o);
        else o_cpu(o);
        return;
    }
    uint is = shallow(r, it);
    bool idx_class_int = is_infer(r, is) && ent(r.c, is).z == 1u;
    bool usize_like = kind_of(r.c, is) == TK_UINT || idx_class_int;
    uint hk = kind_of(r.c, h);
    if ((hk == TK_ARRAY || hk == TK_SLICE) && usize_like) {
        o_eq(o, it, TY_UINT0 + 5u);
        o_eq(o, ty_at(r, p.node), ent(r.c, h).y);
        o_done(o);
        return;
    }
    if (is_infer(r, is) && !idx_class_int && r.phase < 1u) {
        o_wait(o);
        return;
    }
    o_cpu(o);
}

void fire_try(thread Rx& r, Item p, device uint* o) {
    uint h = head(r, ty_at(r, kid0(r, p.node)));
    if (h == NONE) {
        o_wait(o);
        return;
    }
    uint4 e = ent(r.c, h);
    if (e.x != TK_ADT || (e.y != r.option && e.y != r.result)) {
        o_cpu(o);
        return;
    }
    o_eq(o, ty_at(r, p.node), elem(r.c, e.z, 0u));
    if (e.y == r.result) {
        uint q = nd(r, p.node, N_PARENT);
        for (uint i = 0u; i < FUEL_UP; i++) {
            if (q == NONE) break;
            if (nd(r, q, N_KIND) == K_E_CLOSURE) {
                o_cpu(o);
                return;
            }
            q = nd(r, q, N_PARENT);
        }
        if (q != NONE) {
            o_cpu(o);
            return;
        }
        uint ret = 0u;
        if (p.body < r.n_bodies) ret = r.body_ret[p.body];
        else r.c.bad = true;
        uint4 re = ent(r.c, shallow(r, ret));
        if (re.x == TK_ADT && re.y == r.result) {
            uint ev = shallow(r, elem(r.c, re.z, 1u));
            if (is_infer(r, ev)) o_eq(o, ev, elem(r.c, e.z, 1u));
        }
    }
    o_done(o);
}

void wait_method(thread Rx& r, Item p, device uint* o) {
    if (is_infer(r, shallow(r, ty_at(r, kid0(r, p.node)))) && r.phase == 0u) o_wait(o);
    else o_cpu(o);
}
void wait_call(thread Rx& r, Item p, device uint* o) {
    if (head(r, ty_at(r, kid0(r, p.node))) == NONE) o_wait(o);
    else o_cpu(o);
}
void wait_oblig(thread Rx& r, Item p, device uint* o) {
    if (is_unresolved_var(r, elem(r.c, p.b, 0u))) o_wait(o);
    else o_cpu(o);
}
void wait_proj(thread Rx& r, Item p, device uint* o) {
    if (head(r, elem(r.c, ent(r.c, p.a).z, 0u)) == NONE) o_wait(o);
    else o_cpu(o);
}

kernel void chk_fire(ITEM_ARGS) {
    if (tid >= G.n_items) return;
    uint k = items[tid * 8u];
    if (k == PK_PAT || k == PK_FIELD || k == PK_TUPLE_FIELD) return;
    device uint* o = clear_record(outs, tid);
    Rx r;
    Item p;
    if (!load_item(ITEM_PASS, r, p)) {
        o_cpu(o);
        return;
    }
    switch (p.kind) {
        case PK_COERCE: fire_coerce(r, p, o); break;
        case PK_BLOCK: fire_block(r, p, o); break;
        case PK_CAST: fire_cast(r, p, o); break;
        case PK_DEREF: fire_deref(r, p, o); break;
        case PK_UNOP: fire_unop(r, p, o); break;
        case PK_BINOP:
        case PK_ASSIGN_OP: fire_binop(r, p, o); break;
        case PK_INDEX: fire_index(r, p, o); break;
        case PK_TRY: fire_try(r, p, o); break;
        case PK_METHOD: wait_method(r, p, o); break;
        case PK_CALL: wait_call(r, p, o); break;
        case PK_OBLIG: wait_oblig(r, p, o); break;
        case PK_PROJ: wait_proj(r, p, o); break;
        default: o_cpu(o); break;
    }
    if (r.c.bad) o_cpu(o);
}
