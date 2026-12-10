// `fire_field` (gpu/rules.rs) as a kernel of its own: field and tuple-field items.

void fire_field(thread Rx& r, Item p, device uint* o) {
    uint bse = kid0(r, p.node);
    uint h = shallow(r, ty_at(r, bse));
    if (is_infer(r, h)) {
        if (r.phase < 2u) o_wait(o);
        else o_cpu(o);
        return;
    }
    bool tuple = p.kind == PK_TUPLE_FIELD;
    uint idx = nd(r, p.node, N_LITVAL), name = nd(r, p.node, N_PAYLOAD);
    uint cur = h;
    for (uint si = 0u; si <= 10u; si++) {
        uint4 e = ent(r.c, cur);
        uint ft = NONE;
        bool found = false;
        if (e.x == TK_TUPLE && tuple) {
            if (idx < list_len(r.c, e.y)) {
                ft = elem(r.c, e.y, idx);
                found = true;
            }
        } else if (e.x == TK_ADT) {
            uint2 fr = fields(r, e.y);
            uint fd = NONE;
            if (tuple) {
                if (idx < fr.y - fr.x) fd = r.fld[fr.x + idx];
            } else {
                for (uint i = fr.x; i < fr.y; i++) {
                    if (def_name(r, r.fld[i]) == name) {
                        fd = r.fld[i];
                        break;
                    }
                }
            }
            if (fd != NONE) {
                ft = field_ty(r, def_ty(r, fd), e.z);
                if (ft == NONE) {
                    o_cpu(o);
                    return;
                }
                found = true;
            }
        }
        if (found) {
            for (uint i = 0u; i < si; i++) o_adj(o, bse, ADJ_DEREF);
            o_eq(o, ty_at(r, p.node), ft);
            o_done(o);
            return;
        }
        if (si == 10u) break;
        uint next;
        if (is_ref(e.x)) {
            next = e.y;
        } else if (e.x == TK_ADT && e.y == r.boxed) {
            if (list_len(r.c, e.z) == 0u) break;
            next = elem(r.c, e.z, 0u);
        } else if (e.x == TK_ADT) {
            o_cpu(o);
            return;
        } else {
            break;
        }
        cur = shallow(r, next);
        if (is_infer(r, cur)) break;
    }
    if (r.phase >= 2u) o_cpu(o);
    else o_wait(o);
}


kernel void chk_fire_field(ITEM_ARGS) {
    if (tid >= G.n_items) return;
    uint k = items[tid * 8u];
    if (k != PK_FIELD && k != PK_TUPLE_FIELD) return;
    ITEM_BODY(fire_field(r, p, o))
}
