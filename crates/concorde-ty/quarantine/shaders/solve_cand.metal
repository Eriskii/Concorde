// CANDEVAL: evaluate the nested obligations of one candidate of a trait goal; EVAL: evaluate a trait goal completely.
//
// CANDEVAL(goal g, candidate c) for an impl candidate keeps its state in the interned list of impl arguments (`gres.y`,
// one element per impl parameter, UNSET while unbound) and a stage counter (`gaux.x`):
//   1. unify the impl header with the goal's arguments: the first bindings (the list is interned),
//   2. while parameters are unbound: take a predicate `<alias> == Param` whose alias only mentions bound parameters,
//      normalize the alias (SUBST_LIST, NORM_LIST, PROJ children) and bind the parameter to the result (a new list),
//   3. once everything is bound: EVAL every trait predicate (substituted, normalized) and check every projection
//      predicate. The candidate holds if all of them do.
// Other candidate kinds hold without evaluating nested obligations (builtin nested obligations are assumed).
// Result: gres = (status, impl args list, 0, 0).
//
// EVAL(goal): the selected candidate of the TRAIT goal, then CANDEVAL of it; the result repeats TRAIT's words, with the
// final impl arguments.

inline bool trivially_sized(uint kind, uint lk) {
    if (lk == LK_POINTEE_SIZED) return true;
    switch (kind) {
        case TK_INT: case TK_UINT: case TK_FLOAT: case TK_BOOL: case TK_CHAR: case TK_NEVER: case TK_REF: case TK_REF_MUT:
        case TK_PTR_CONST: case TK_PTR_MUT: case TK_FN_DEF: case TK_FN_PTR: return true;
        case TK_STR: case TK_SLICE: case TK_DYN: return lk == LK_META_SIZED;
        default: return false;
    }
}

kernel void sv_step_cand(
    TABS_PARAMS,
    GOAL_PARAMS,
    ROUND_PARAMS,
    constant uint& n [[buffer(28)]],
    device const uint2* envs [[buffer(29)]],
    device const uint4* ecl  [[buffer(30)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) return;
    uint g = act[i];
    uint4 k = gk[g];
    if ((k.x >> 24) != OP_CANDEVAL) return;
    if (gst2[g] == ST_NEW) gst2[g] = ST_ACTIVE;
    uint pg = k.y, cd = k.z;
    if ((cd >> 28) != CAND_IMPL) { fin_imm(gres, gst2, g, RS_OK, 0u); return; }
    uint4 kg = gk[pg];
    uint args = kg.y, env = kg.z;
    uint rec = cd & 0xFFFFFFFu;
    uint impl_def = irec0[rec].x;
    uint np = dy[impl_def].x;
    if (np > MAXP) { fin_err(gres, gst2, g, WHY_MANY_PARAMS); return; }
    UCtx uc = { ents, pool };
    uint binds[MAXP];
    for (uint q = 0u; q < MAXP; q++) binds[q] = UNSET;
    if (gaux[g].y == 0u) {
        if (unify_lists(uc, irec1[rec].y, args, binds, false) == 0u) { fin_imm(gres, gst2, g, RS_NO, EMPTY_LIST); return; }
        gaux[g].y = 1u;
        if (np == 0u) { gres[g].y = EMPTY_LIST; return; }
        for (uint q = 0u; q < np; q++) lsc[i * LW + q] = binds[q];
        lreq[i] = uint2(i * LW, np);
        mode[i] = M_LIST | M_DST(1u);
        return;
    }
    uint blist = np == 0u ? EMPTY_LIST : gres[g].y;
    uint boundmask = 0u;
    bool unbound = false;
    for (uint q = 0u; q < np; q++) {
        binds[q] = pool[blist + q];
        if (binds[q] != UNSET) boundmask |= 1u << q; else unbound = true;
    }
    uint first = dx[impl_def].z, nrows = dx[impl_def].w;
    if (unbound) {
        if (gaux[g].x >= 6u) { fin_err(gres, gst2, g, WHY_UNBOUND); return; }
        for (uint j = 0u; j < nrows; j++) {
            uint4 row = prow0[psort[first + j]];
            if ((row.y & 0xFFu) != 2u || (((row.y >> 8) & 0xFFu) & 1u) == 0u) continue;
            uint term = row.w;
            if (term == UNSET || term == 0u || (term & CONST_TAG) != 0u) continue;
            uint4 te = ents[term];
            if (te.x != TK_PARAM || te.y >= np || binds[te.y] != UNSET) continue;
            uint4 ae = ents[row.z];
            if (ae.x != TK_ALIAS_PROJ) continue;
            uint need = 0u, na2 = pool[ae.z - 1u];
            for (uint q = 0u; q < na2; q++) need |= mask_ty(ents, pool, pool[ae.z + q]);
            if ((need & ~boundmask) != 0u) continue;
            uint l2 = 0u;
            uint c = inst_list(ents, pool, gk, gst, gres, gtab, sp, rq, nreq, i, ae.z, blist, env, l2);
            if (c == 0u) return;
            if (c >= 2u) { fin_err(gres, gst2, g, WHY_CHILD); return; }
            uint tv = 0u, st = RS_OK;
            c = child_value(gk, gst, gres, gtab, sp, rq, nreq, i, uint4(key0(OP_PROJ, ae.y), l2, env, 0u), tv, st);
            if (c == 0u) return;
            if (c == 2u) { fin_imm(gres, gst2, g, RS_NO, blist); return; }
            if (c == 3u || st == RS_AMBIG) { fin_err(gres, gst2, g, WHY_CHILD); return; }
            binds[te.y] = tv;
            for (uint q = 0u; q < np; q++) lsc[i * LW + q] = binds[q];
            lreq[i] = uint2(i * LW, np);
            mode[i] = M_LIST | M_DST(1u);
            gaux[g].x += 1u;
            return;
        }
        fin_err(gres, gst2, g, WHY_UNBOUND);
        return;
    }
    // Everything is bound: evaluate the nested obligations.
    bool pending = false, no = false, amb = false, err = false;
    for (uint j = 0u; j < nrows; j++) {
        uint4 row = prow0[psort[first + j]];
        uint kind = row.y & 0xFFu;
        if ((((row.y >> 8) & 0xFFu) & 1u) == 0u) continue;
        if (kind == 1u) {
            if (((row.y >> 16) & 1u) != 0u || row.z == 0u) continue;
            uint trd = row.w, L = row.z;
            uint lk = dx[trd].y;
            if (lk == LK_SIZED || lk == LK_META_SIZED || lk == LK_POINTEE_SIZED) {
                uint s0 = pool[L];
                uint4 e0 = ents[s0];
                uint st_ty = (e0.x == TK_PARAM && e0.y < np) ? binds[e0.y] : s0;
                if (trivially_sized(ents[st_ty].x, lk)) continue;
            }
            uint l2 = 0u;
            uint c = inst_list(ents, pool, gk, gst, gres, gtab, sp, rq, nreq, i, L, blist, env, l2);
            if (c == 0u) { pending = true; continue; }
            if (c >= 2u) { err = true; continue; }
            uint v = 0u, st = RS_OK;
            c = child_value(gk, gst, gres, gtab, sp, rq, nreq, i, uint4(key0(OP_EVAL, trd), l2, env, 0u), v, st);
            if (c == 0u) pending = true;
            else if (c == 2u) no = true;
            else if (c == 3u) err = true;
            else if (st == RS_AMBIG) amb = true;
        } else if (kind == 2u) {
            uint4 ae = ents[row.z];
            if (ae.x != TK_ALIAS_PROJ) continue;
            uint l2 = 0u;
            uint c = inst_list(ents, pool, gk, gst, gres, gtab, sp, rq, nreq, i, ae.z, blist, env, l2);
            if (c == 0u) { pending = true; continue; }
            if (c >= 2u) { err = true; continue; }
            uint pv = 0u, st = RS_OK;
            c = child_value(gk, gst, gres, gtab, sp, rq, nreq, i, uint4(key0(OP_PROJ, ae.y), l2, env, 0u), pv, st);
            // the expected term: a bound parameter, or the substituted and normalized type
            uint term = row.w, want = term;
            if (term != UNSET && term != 0u && (term & CONST_TAG) == 0u) {
                uint4 te = ents[term];
                if (te.x == TK_PARAM && te.y < np) want = binds[te.y];
                else if ((te.w & TF_HAS_PARAM) != 0u) {
                    uint c2 = child_value(gk, gst, gres, gtab, sp, rq, nreq, i, uint4(key0(OP_SUBST_TY, 0u), term, blist, 0u), want, st);
                    if (c2 != 1u) { if (c2 == 0u) pending = true; else err = true; continue; }
                }
                if ((ents[want].w & TF_HAS_PROJ) != 0u) {
                    uint c3 = child_value(gk, gst, gres, gtab, sp, rq, nreq, i, uint4(key0(OP_NORM_TY, 0u), want, env, 0u), want, st);
                    if (c3 != 1u) { if (c3 == 0u) pending = true; else err = true; continue; }
                }
            }
            if (c == 0u) pending = true;
            else if (c == 2u) no = true;
            else if (c == 3u) err = true;
            else if (st == RS_AMBIG) amb = true;
            else if (pv != want) no = true;
        }
    }
    if (no) { fin_imm(gres, gst2, g, RS_NO, blist); return; }
    if (pending) return;
    if (err) { fin_err(gres, gst2, g, WHY_CHILD); return; }
    fin_imm(gres, gst2, g, amb ? RS_AMBIG : RS_OK, blist);
}

kernel void sv_step_eval(
    TABS_PARAMS,
    GOAL_PARAMS,
    ROUND_PARAMS,
    constant uint& n [[buffer(28)]],
    device const uint2* envs [[buffer(29)]],
    device const uint4* ecl  [[buffer(30)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) return;
    uint g = act[i];
    uint4 k = gk[g];
    if ((k.x >> 24) != OP_EVAL) return;
    if (gst2[g] == ST_NEW) gst2[g] = ST_ACTIVE;
    uint4 tk = uint4(key0(OP_TRAIT, k.x & 0xFFFFFFu), k.y, k.z, 0u);
    uint tg = find_goal(gk, gtab, sp, tk);
    if (tg == NONE) { push_req(rq, nreq, i, tk); return; }
    if (gst[tg] != ST_DONE) return;
    uint4 tr = gres[tg];
    uint s = rs_of(tr);
    if (s != RS_OK) {
        if (s == RS_ERR) fin_err(gres, gst2, g, WHY_CHILD);
        else fin_imm(gres, gst2, g, s, 0u);
        return;
    }
    uint cand = (tr.x >> RF_CAND_SHIFT) & 15u;
    uint flags = (cand << RF_CAND_SHIFT) | (tr.x & RF_AUTO);
    if (cand != CAND_IMPL) {
        gres[g] = uint4(RS_OK | flags | RF_EVAL, tr.y, tr.z, 0u);
        gst2[g] = ST_DONE;
        return;
    }
    uint4 ck = uint4(key0(OP_CANDEVAL, 0u), tg, (CAND_IMPL << 28) | tr.y, 0u);
    uint cg = find_goal(gk, gtab, sp, ck);
    if (cg == NONE) { push_req(rq, nreq, i, ck); return; }
    if (gst[cg] != ST_DONE) return;
    uint4 cr = gres[cg];
    uint cs = rs_of(cr);
    if (cs == RS_ERR) { fin_err(gres, gst2, g, WHY_CHILD); return; }
    gres[g] = uint4(cs | flags | (cs == RS_OK ? RF_EVAL : 0u), tr.y, cr.y, 0u);
    gst2[g] = ST_DONE;
}
