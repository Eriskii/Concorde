// Fold goals: substitute generic arguments (SUBST_TY / SUBST_LIST) and normalize aliases (NORM_TY / NORM_LIST).
//
// A fold goal looks at the children of its type (or at the elements of its list), resolves the leaves itself (a
// parameter becomes its argument, a type without parameters / aliases stays) and asks for a child goal for every
// composite child that still has work to do. The children are found again by key every round (the table is the only
// state), so a goal needs no storage of its own. When every element has a result the goal builds the new list and the
// new type through the interner (list pass, then type pass, in the same round) and finishes.


kernel void sv_step_fold(
    TABS_PARAMS,
    GOAL_PARAMS,
    ROUND_PARAMS,
    constant uint& n [[buffer(28)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) return;
    uint g = act[i];
    uint4 k = gk[g];
    uint op = k.x >> 24;
    if (op < OP_NORM_TY || op > OP_SUBST_LIST) return;
    if (gst2[g] == ST_NEW) gst2[g] = ST_ACTIVE;
    bool subst = op >= OP_SUBST_TY;
    bool is_list = (op == OP_NORM_LIST || op == OP_SUBST_LIST);
    uint x = k.y, cx = k.z;
    uint need = subst ? TF_HAS_PARAM : TF_HAS_PROJ;
    uint cop = subst ? OP_SUBST_TY : OP_NORM_TY;
    uint kind = 0u, ea = 0u, eb = 0u, layout = 0u, lst = 0u;
    uint el[MAXE];
    uint res[MAXE];
    uint ne = 0u;
    bool single = false, array = false;
    if (is_list) {
        lst = x;
        layout = k.w;
        ne = pool[x - 1u];
    } else {
        uint4 e = ents[x];
        kind = e.x;
        ea = e.y;
        eb = e.z;
        if ((e.w & need) == 0u) { fin_imm(gres, gst2, g, RS_OK, x); return; }
        if (subst && kind == TK_PARAM) { fin_imm(gres, gst2, g, RS_OK, arg_of(pool, cx, ea)); return; }
        switch (kind) {
            case TK_SLICE: case TK_PTR_CONST: case TK_PTR_MUT: case TK_REF: case TK_REF_MUT:
                single = true; el[0] = ea; ne = 1u; break;
            case TK_ARRAY:
                array = true; el[0] = ea; el[1] = CONST_TAG | eb; ne = 2u; break;
            case TK_TUPLE: lst = ea; break;
            case TK_FN_PTR: lst = ea; layout = 1u; break;
            case TK_DYN: lst = ea; layout = 2u; break;
            case TK_ADT: case TK_FN_DEF: case TK_CLOSURE: case TK_ALIAS_OPAQUE: case TK_ALIAS_INHERENT: case TK_ALIAS_FREE:
                lst = eb; break;
            case TK_ALIAS_PROJ: lst = eb; break;
            default: fin_imm(gres, gst2, g, RS_OK, x); return;
        }
        if (lst != 0u) ne = pool[lst - 1u];
    }
    if (ne > MAXE) { fin_err(gres, gst2, g, WHY_CAPACITY); return; }
    if (lst != 0u) for (uint j = 0u; j < ne; j++) el[j] = pool[lst + j];

    uint accum = RS_OK;
    // Normalizing an alias: its arguments first, then the projection goal itself.
    if (!subst && !is_list && kind == TK_ALIAS_PROJ) {
        uint args = eb;
        bool args_need = false;
        for (uint j = 0u; j < ne; j++) args_need = args_need || ((eflags(ents, pool, el[j]) & TF_HAS_PROJ) != 0u);
        if (args_need) {
            uint4 ck = uint4(key0(OP_NORM_LIST, 0u), eb, cx, 0u);
            uint c = find_goal(gk, gtab, sp, ck);
            if (c == NONE) { push_req(rq, nreq, i, ck); return; }
            if (gst[c] != ST_DONE) return;
            uint4 cr = gres[c];
            if (rs_of(cr) == RS_ERR) { fin_err(gres, gst2, g, WHY_CHILD); return; }
            if (rs_of(cr) == RS_AMBIG) accum = RS_AMBIG;
            args = cr.y;
        }
        uint4 pk = uint4(key0(OP_PROJ, ea), args, cx, 0u);
        uint c = find_goal(gk, gtab, sp, pk);
        if (c == NONE) { push_req(rq, nreq, i, pk); return; }
        if (gst[c] != ST_DONE) return;
        uint4 cr = gres[c];
        uint s = rs_of(cr);
        if (s == RS_OK || s == RS_RIGID) fin_imm(gres, gst2, g, accum, cr.y);
        else if (s == RS_AMBIG) fin_imm(gres, gst2, g, RS_AMBIG, cr.y);
        else fin_err(gres, gst2, g, WHY_CHILD);
        return;
    }

    uint pending = 0u;
    bool err = false;
    for (uint j = 0u; j < ne; j++) {
        uint e = el[j];
        res[j] = e;
        if (is_list && !slot_is_ty(pool, lst, layout, j)) continue;
        if (e == UNSET || e == 0u || (e & CONST_TAG) != 0u) {
            // consts: a parameter takes its argument (substitution only), everything else stays
            if (subst && e != UNSET && e != 0u) {
                uint c = e & ~CONST_TAG;
                if (pool[c] == CK_PARAM) res[j] = arg_of(pool, cx, pool[c + 1u]);
            }
            continue;
        }
        uint4 t = ents[e];
        if ((t.w & need) == 0u) continue;
        if (subst && t.x == TK_PARAM) { res[j] = arg_of(pool, cx, t.y); continue; }
        uint4 ck = uint4(key0(cop, 0u), e, cx, 0u);
        uint c = find_goal(gk, gtab, sp, ck);
        if (c == NONE) { pending++; push_req(rq, nreq, i, ck); continue; }
        if (gst[c] != ST_DONE) { pending++; continue; }
        uint4 cr = gres[c];
        uint s = rs_of(cr);
        if (s == RS_ERR) err = true;
        else if (s == RS_AMBIG) accum = RS_AMBIG;
        res[j] = cr.y;
    }
    if (pending != 0u) return;
    if (err) { fin_err(gres, gst2, g, WHY_CHILD); return; }
    bool changed = false;
    for (uint j = 0u; j < ne; j++) changed = changed || (res[j] != el[j]);
    if (!changed) { fin_imm(gres, gst2, g, accum, x); return; }

    gres[g] = uint4(accum, 0u, 0u, 0u);
    gst2[g] = ST_DONE;
    if (is_list) {
        for (uint j = 0u; j < ne; j++) lsc[i * LW + j] = res[j];
        lreq[i] = uint2(i * LW, ne);
        mode[i] = M_LIST | M_DST(1u);
        return;
    }
    uint fl = own_ty_flags(kind);
    for (uint j = 0u; j < ne; j++) {
        if (lst == 0u || slot_is_ty(pool, lst, layout, j)) fl |= eflags(ents, pool, res[j]);
    }
    if (single) {
        treq[i] = uint4(kind, res[0], 0u, fl);
        mode[i] = M_TYPE | M_DST(1u);
    } else if (array) {
        uint bc = ((res[1] & CONST_TAG) != 0u && res[1] != UNSET) ? (res[1] & ~CONST_TAG) : eb;
        treq[i] = uint4(TK_ARRAY, res[0], bc, fl);
        mode[i] = M_TYPE | M_DST(1u);
    } else {
        for (uint j = 0u; j < ne; j++) lsc[i * LW + j] = res[j];
        lreq[i] = uint2(i * LW, ne);
        if (kind == TK_TUPLE || kind == TK_FN_PTR || kind == TK_DYN) {
            treq[i] = uint4(kind, 0u, 0u, fl);
            mode[i] = M_LIST | M_TYPE | M_PATCH_A | M_DST(1u);
        } else {
            treq[i] = uint4(kind, ea, 0u, fl);
            mode[i] = M_LIST | M_TYPE | M_PATCH_B | M_DST(1u);
        }
    }
}
