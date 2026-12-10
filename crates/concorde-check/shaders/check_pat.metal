// `fire_pat` (gpu/rules_pat.rs) as a kernel of its own. Sub-pattern lists are walked twice (count and `..` position,
// then the elements) instead of being stored.

inline void set_child(thread Rx& r, device uint* o, uint c, uint t, uint mode) {
    o_eq(o, pexp_at(r, c), t);
    o_bm(o, c, mode);
}

inline void bind_node(thread Rx& r, device uint* o, uint g, uint x, uint mode) {
    if (mode != 0u) {
        o_cpu(o);
        return;
    }
    o_eq(o, ty_at(r, g), x);
}

inline uint path_def_of(thread Rx& r, uint g) {
    uint pn = g;
    if (nd(r, g, N_KIND) != K_PAT_PATH) {
        uint c = kid0(r, g);
        if (c == NONE || nd(r, c, N_KIND) != K_PAT_PATH) return NONE;
        pn = c;
    }
    uint rs = nd(r, pn, N_RES);
    if (rs == 0u || (nd(r, pn, N_REST) & 0xFFu) != 0u || (rs >> RES_SHIFT) != RES_DEF) return NONE;
    return rs & RES_MASK;
}

inline uint mode_of(uint fl, uint m) {
    if ((fl & F_PAT_REF) != 0u) return (fl & F_PAT_MUT) != 0u ? 2u : 1u;
    return m;
}

// `relate_seq` over the children of `g` after the first `skip`, against a list (`l`, elements) or the fields of an
// ADT pattern (`fr`, substituted by `field_ty` with `args`).
void relate_seq(thread Rx& r, device uint* o, uint g, uint skip, bool use_list, uint l, uint2 fr, uint args, uint mode) {
    uint n = 0u, rest = NONE;
    Kids k = kids_of(r, g);
    for (uint i = 0u; i < skip; i++) kids_next(r, k);
    for (uint c = kids_next(r, k); c != NONE; c = kids_next(r, k)) {
        if (rest == NONE && nd(r, c, N_KIND) == K_PAT_REST) rest = n;
        n++;
    }
    uint ne = use_list ? list_len(r.c, l) : fr.y - fr.x;
    k = kids_of(r, g);
    for (uint i = 0u; i < skip; i++) kids_next(r, k);
    uint j = 0u;
    for (uint c = kids_next(r, k); c != NONE; c = kids_next(r, k), j++) {
        if (nd(r, c, N_KIND) == K_PAT_REST) continue;
        uint idx = j;
        if (rest != NONE && j > rest) idx = ne >= n - j ? ne - (n - j) : NONE;
        if (idx != NONE && idx < ne) {
            uint e = use_list ? elem(r.c, l, idx) : field_ty(r, def_ty(r, r.fld[fr.x + idx]), args);
            set_child(r, o, c, e, mode);
        } else {
            o_mismatch(o);
        }
    }
}

void fire_pat(thread Rx& r, Item p, device uint* o) {
    uint g = p.node;
    uint kd = nd(r, g, N_KIND);
    uint x = pexp_at(r, g);
    uint m = bm_at(r, g);
    if (m == 255u) {
        o_wait(o);
        return;
    }
    uint t = ty_at(r, g);
    uint path_def = NONE;
    if (kd == K_PAT_IDENT) {
        uint rr = nd(r, g, N_RES);
        if (rr != 0u && (rr >> RES_SHIFT) == RES_DEF) {
            path_def = rr & RES_MASK;
        } else {
            bind_node(r, o, g, x, mode_of(nd(r, g, N_FLAGS), m));
            Kids k = kids_of(r, g);
            for (uint c = kids_next(r, k); c != NONE; c = kids_next(r, k)) set_child(r, o, c, x, m);
            o_done(o);
            return;
        }
    }
    if (kd == K_PAT_PAREN || kd == K_PAT_OR) {
        Kids k = kids_of(r, g);
        for (uint c = kids_next(r, k); c != NONE; c = kids_next(r, k)) set_child(r, o, c, x, m);
        o_eq(o, t, x);
        o_done(o);
        return;
    }
    if (kd == K_PAT_REF) {
        uint xs = head(r, x);
        if (xs == NONE) {
            if (r.phase >= 1u) o_cpu(o);
            else o_wait(o);
            return;
        }
        if (!is_ref(kind_of(r.c, xs))) {
            o_eq(o, t, x);
            o_done(o);
            return;
        }
        set_child(r, o, kid0(r, g), ent(r.c, xs).y, 0u);
        o_eq(o, t, xs);
        o_done(o);
        return;
    }
    bool no_peel;
    if (kd == K_PAT_LIT) {
        uint l = nd(r, g, N_LIT);
        no_peel = l == LIT_STR || l == LIT_BYTESTR;
    } else if (kd == K_PAT_PATH) {
        uint d = path_def_of(r, g);
        uint dk = def_kind(r, d);
        no_peel = d != NONE && (dk == DK_CONST || dk == DK_ASSOC_CONST);
    } else {
        uint dk = def_kind(r, path_def);
        no_peel = path_def != NONE && (dk == DK_CONST || dk == DK_ASSOC_CONST || dk == DK_STATIC);
    }
    uint xs = head(r, x);
    if (xs == NONE) {
        if (r.phase >= 1u) {
            xs = shallow(r, x);
        } else {
            o_wait(o);
            return;
        }
    }
    uint mode = m, peeled = 0u;
    bool peel_done = no_peel;
    for (uint i = 0u; i < FUEL_PEEL; i++) {
        if (peel_done || !is_ref(kind_of(r.c, xs))) {
            peel_done = true;
            break;
        }
        uint4 e = ent(r.c, xs);
        mode = (e.x == TK_REF || mode == 1u) ? 1u : 2u;
        xs = shallow(r, e.y);
        peeled++;
    }
    if (!peel_done) {
        o_cpu(o);
        return;
    }
    if (peeled > 0u) o_padj(o, peeled);
    uint pt = xs;
    if (kd == K_PAT_TUPLE) {
        bool has_rest = false;
        Kids k = kids_of(r, g);
        for (uint c = kids_next(r, k); c != NONE; c = kids_next(r, k)) has_rest = has_rest || nd(r, c, N_KIND) == K_PAT_REST;
        if (kind_of(r.c, pt) == TK_TUPLE) {
            relate_seq(r, o, g, 0u, true, ent(r.c, pt).y, uint2(0u), 0u, mode);
            o_eq(o, t, pt);
            o_done(o);
            return;
        }
        if (is_infer(r, pt) && !has_rest) {
            o_cpu(o);
            return;
        }
        if (is_infer(r, pt)) {
            o_wait(o);
            return;
        }
        o_mismatch(o);
        o_done(o);
        return;
    }
    if (kd == K_PAT_TUPLE_STRUCT || kd == K_PAT_STRUCT || kd == K_PAT_PATH || kd == K_PAT_IDENT) {
        uint d = path_def != NONE ? path_def : path_def_of(r, g);
        if (d == NONE) {
            o_cpu(o);
            return;
        }
        uint dk = def_kind(r, d);
        if (dk == DK_CONST || dk == DK_ASSOC_CONST || dk == DK_STATIC) {
            o_eq(o, pt, def_ty(r, d));
            o_eq(o, t, pt);
            o_done(o);
            return;
        }
        if (!(dk == DK_STRUCT || dk == DK_VARIANT || dk == DK_UNION)) {
            o_cpu(o);
            return;
        }
        uint adt = adt_of(r, d);
        if (!(kind_of(r.c, pt) == TK_ADT && ent(r.c, pt).y == adt)) {
            o_cpu(o);
            return;
        }
        uint args = ent(r.c, pt).z;
        uint2 fr = fields(r, d);
        for (uint i = fr.x; i < fr.y; i++) {
            if (field_ty(r, def_ty(r, r.fld[i]), args) == NONE) {
                o_cpu(o);
                return;
            }
        }
        if (kd == K_PAT_TUPLE_STRUCT) {
            relate_seq(r, o, g, 1u, false, 0u, fr, args, mode);
        } else if (kd == K_PAT_STRUCT) {
            Kids k = kids_of(r, g);
            kids_next(r, k);
            for (uint c = kids_next(r, k); c != NONE; c = kids_next(r, k)) {
                if (nd(r, c, N_KIND) != K_PAT_FIELD) continue;
                uint name = nd(r, c, N_PAYLOAD);
                uint fi = NONE;
                for (uint i = fr.x; i < fr.y; i++) {
                    if (def_name(r, r.fld[i]) == name) {
                        fi = i;
                        break;
                    }
                }
                if (fi == NONE) {
                    o_cpu(o);
                    return;
                }
                uint ft = field_ty(r, def_ty(r, r.fld[fi]), args);
                uint fl = nd(r, c, N_FLAGS);
                if ((fl & F_SHORTHAND) != 0u) {
                    bind_node(r, o, c, ft, mode_of(fl, mode));
                } else {
                    uint sc = kid0(r, c);
                    if (sc != NONE) {
                        set_child(r, o, sc, ft, mode);
                        o_eq(o, ty_at(r, c), ft);
                    }
                }
            }
        }
        o_eq(o, t, pt);
        o_done(o);
        return;
    }
    if (kd == K_PAT_LIT) {
        uint lt = nd(r, g, N_LITTY);
        if (lt == NONE) {
            o_cpu(o);
            return;
        }
        if (lt != 0u) o_eq(o, t, lt);
        o_eq(o, t, pt);
        o_done(o);
        return;
    }
    if (kd == K_PAT_RANGE) {
        Kids k = kids_of(r, g);
        for (uint c = kids_next(r, k); c != NONE; c = kids_next(r, k)) set_child(r, o, c, pt, mode);
        o_eq(o, t, pt);
        o_done(o);
        return;
    }
    if (kd == K_PAT_SLICE) {
        uint pk = kind_of(r.c, pt);
        if (pk == TK_INFER) {
            o_wait(o);
            return;
        }
        if (pk != TK_SLICE && pk != TK_ARRAY) {
            o_mismatch(o);
            o_done(o);
            return;
        }
        uint e = ent(r.c, pt).y;
        Kids k = kids_of(r, g);
        for (uint c = kids_next(r, k); c != NONE; c = kids_next(r, k)) {
            uint c0 = kid0(r, c);
            if (nd(r, c, N_KIND) == K_PAT_IDENT && c0 != NONE && nd(r, c0, N_KIND) == K_PAT_REST) {
                o_cpu(o);
                return;
            }
        }
        k = kids_of(r, g);
        for (uint c = kids_next(r, k); c != NONE; c = kids_next(r, k)) {
            if (nd(r, c, N_KIND) != K_PAT_REST) set_child(r, o, c, e, mode);
        }
        o_eq(o, t, pt);
        o_done(o);
        return;
    }
    o_cpu(o);
}

kernel void chk_fire_pat(ITEM_ARGS) {
    if (tid >= G.n_items || items[tid * 8u] != PK_PAT) return;
    ITEM_BODY(fire_pat(r, p, o))
}
