// PROJ goals: normalize `<Self as Trait<Args>>::Name<Own>`.
//
// The trait goal `Self: Trait<Args>` is selected first; then, by candidate:
//   IMPL     the assoc type of the impl (or of a less specialized impl, or the trait's default), substituted with the
//            impl's arguments (SUBST_TY), then normalized (NORM_TY)
//   ENV      a projection where-clause of the param env, else the alias stays rigid
//   BUILTIN  FnOnce::Output of fn pointers, fn defs and closures, Pointee::Metadata, DiscriminantKind::Discriminant
//   OBJECT   the binding of the `dyn` type
// Result: gres = (status, term, 0, 0); a rigid alias (`RS_RIGID`) is returned as the alias type itself.

kernel void sv_step_proj(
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
    if ((k.x >> 24) != OP_PROJ) return;
    if (gst2[g] == ST_NEW) gst2[g] = ST_ACTIVE;
    uint item = k.x & 0xFFFFFFu, args = k.y, env = k.z;
    uint4 idy = dy[item];
    if ((idy.z & DYF_IN_TRAIT) == 0u) { fin_err(gres, gst2, g, WHY_UNSUPPORTED_TY); return; }
    uint trait = idy.w;
    uint ntr = dy[trait].x;
    uint na = pool[args - 1u];
    if (na < ntr || ntr == 0u) { fin_err(gres, gst2, g, WHY_UNSUPPORTED_TY); return; }
    uint targs = args;
    if (na > ntr) {
        uint pre = gres[g].w;
        if (pre == 0u) {
            for (uint q = 0u; q < ntr; q++) lsc[i * LW + q] = pool[args + q];
            lreq[i] = uint2(i * LW, ntr);
            mode[i] = M_LIST | M_DST(3u);
            return;
        }
        targs = pre;
    }
    uint self = pool[args];
    uint4 se = ents[self];
    if (se.x == TK_INFER) { fin_imm(gres, gst2, g, RS_AMBIG, 0u); return; }
    uint st = RS_OK;
    uint4 tk = uint4(key0(OP_TRAIT, trait), targs, env, 0u);
    uint tg = find_goal(gk, gtab, sp, tk);
    if (tg == NONE) { push_req(rq, nreq, i, tk); return; }
    if (gst[tg] != ST_DONE) return;
    uint4 tr = gres[tg];
    uint trs = rs_of(tr);
    if (trs == RS_AMBIG) { fin_imm(gres, gst2, g, RS_AMBIG, 0u); return; }
    if (trs != RS_OK) { gres[g] = uint4(trs == RS_NO ? RS_NO : (RS_ERR | (WHY_CHILD << RF_WHY_SHIFT)), 0u, 0u, 0u); gst2[g] = ST_DONE; return; }
    uint cand = (tr.x >> RF_CAND_SHIFT) & 15u;
    uint term = 0u;      // the unnormalized value (a type id)
    bool have = false;
    bool rigid = false;
    uint name = d0[item].z;

    if (cand == CAND_IMPL) {
        uint rec = tr.y;
        uint impl_def = irec0[rec].x;
        uint leaf = assoc_find(aent, sp.n_aent, impl_def, 0u, name);
        uint sargs = tr.z;
        uint v = 0u;
        if (leaf != NONE) {
            v = dx[leaf].x;
            if (na > ntr) { fin_err(gres, gst2, g, WHY_UNSUPPORTED_TY); return; }
        } else {
            uint r2 = rec;
            for (uint q = 0u; q < 8u && leaf == NONE; q++) {
                r2 = spec[r2];
                if (r2 == NONE) break;
                leaf = assoc_find(aent, sp.n_aent, irec0[r2].x, 0u, name);
            }
            if (leaf != NONE) { fin_err(gres, gst2, g, WHY_UNSUPPORTED_TY); return; }
            if ((idy.z & DYF_HAS_VALUE) == 0u) { fin_err(gres, gst2, g, WHY_UNSUPPORTED_TY); return; }
            v = dx[item].x;
            sargs = args;
        }
        if (v == 0u) { fin_err(gres, gst2, g, WHY_UNSUPPORTED_TY); return; }
        if ((ents[v].w & TF_HAS_PARAM) != 0u) {
            uint c = child_value(gk, gst, gres, gtab, sp, rq, nreq, i, uint4(key0(OP_SUBST_TY, 0u), v, sargs, 0u), term, st);
            if (c == 0u) return;
            if (c >= 2u) { fin_err(gres, gst2, g, WHY_CHILD); return; }
        } else {
            term = v;
        }
        have = true;
    } else if (cand == CAND_ENV) {
        for (uint c = envs[env].x; c < envs[env].x + envs[env].y && !have; c++) {
            uint4 cl = ecl[c];
            if (cl.x == 2u && cl.y == item && cl.z == args) { term = cl.w; have = true; }
        }
        rigid = !have;
    } else if (cand == CAND_BUILTIN) {
        uint what = dx[item].y;
        uint sk = se.x;
        if (what == LK_FN_ONCE_OUTPUT) {
            uint sigl = 0u;
            if (sk == TK_FN_PTR) sigl = se.y;
            else if (sk == TK_CLOSURE) {
                uint len = pool[se.z - 1u];
                if (len < 3u) { fin_err(gres, gst2, g, WHY_UNSUPPORTED_TY); return; }
                sigl = ents[pool[se.z + len - 2u]].y;
            } else if (sk == TK_FN_DEF) {
                uint skel = dx[se.y].x;
                uint sig = 0u;
                if (skel == 0u) { fin_err(gres, gst2, g, WHY_UNSUPPORTED_TY); return; }
                if ((ents[skel].w & TF_HAS_PARAM) != 0u) {
                    uint c = child_value(gk, gst, gres, gtab, sp, rq, nreq, i, uint4(key0(OP_SUBST_TY, 0u), skel, se.z, 0u), sig, st);
                    if (c == 0u) return;
                    if (c >= 2u) { fin_err(gres, gst2, g, WHY_CHILD); return; }
                } else {
                    sig = skel;
                }
                sigl = ents[sig].y;
            } else { fin_err(gres, gst2, g, WHY_BUILTIN); return; }
            term = pool[sigl + pool[sigl - 1u] - 1u];
            have = true;
        } else if (what == LK_METADATA_TYPE) {
            if (sk == TK_SLICE || sk == TK_STR) term = TY_UINT0 + 5u;
            else if (sk == TK_DYN || sk == TK_FOREIGN || sk == TK_PARAM || sk == TK_ALIAS_PROJ || sk == TK_ADT) { fin_err(gres, gst2, g, WHY_BUILTIN); return; }
            else term = TY_UNIT;
            have = true;
        } else if (what == LK_DISCRIMINANT_TYPE) {
            if (sk == TK_ADT && (d0[se.y].y & 0xFFu) == DK_ENUM) term = TY_INT0 + 5u;
            else term = TY_UINT0;
            have = true;
        } else { fin_err(gres, gst2, g, WHY_BUILTIN); return; }
    } else if (cand == CAND_OBJECT) {
        uint dl = se.y;
        uint p = 2u + pool[dl + 1u];
        uint q = p + 1u + pool[dl + p];
        uint nb = pool[dl + q];
        for (uint j = 0u; j < nb && !have; j++) {
            if (pool[dl + q + 1u + 2u * j] == item) { term = pool[dl + q + 2u + 2u * j]; have = true; }
        }
        rigid = !have;
    } else {
        fin_err(gres, gst2, g, WHY_BUILTIN);
        return;
    }

    if (rigid) {
        uint fl = TF_HAS_PROJ;
        for (uint q = 0u; q < na; q++) fl |= eflags(ents, pool, pool[args + q]);
        gres[g] = uint4(RS_RIGID, 0u, 0u, 0u);
        gst2[g] = ST_DONE;
        treq[i] = uint4(TK_ALIAS_PROJ, item, args, fl);
        mode[i] = M_TYPE | M_DST(1u);
        return;
    }
    // Normalize what the value still mentions.
    if ((ents[term].w & TF_HAS_PROJ) != 0u) {
        uint nt = 0u;
        uint c = child_value(gk, gst, gres, gtab, sp, rq, nreq, i, uint4(key0(OP_NORM_TY, 0u), term, env, 0u), nt, st);
        if (c == 0u) return;
        if (c >= 2u) { fin_err(gres, gst2, g, WHY_CHILD); return; }
        term = nt;
    }
    gres[g] = uint4(st | (cand << RF_CAND_SHIFT), term, 0u, 0u);
    gst2[g] = ST_DONE;
}
