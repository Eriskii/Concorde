// TRAIT goals: select a candidate for `Self: Trait<Args>`.
//
// Candidates (a candidate id is `kind << 28 | payload`):
//   ENV      payload = clause index in `ecl` (where-clauses of the goal's param env)
//   BUILTIN  payload = class << 12 | lang kind of the trait (class 1: no nested obligations, 2: nested, 3: primitive
//            fallback for impls that macro expansion makes and this crate may not see yet)
//   OBJECT   `dyn Trait` is the goal's self type and its principal is the goal's trait
//   IMPL     payload = impl record index (header unified with the goal's arguments)
//   AUTO     an auto trait, assumed to hold
// Winnowing follows rustc: a where-clause beats everything, object candidates beat impls, builtin candidates
// without nested obligations beat impls (primitive fallbacks lose to them), an impl that specializes another
// drops it. Several impls left: the nested obligations decide (CANDEVAL), not implemented in this step yet.
// A single candidate is selected without looking at its nested obligations, like rustc.
//
// Result: gres = (status | candidate kind << 8 | flags, payload, impl args list (impl candidates), 0).

#define CLASS_TRIVIAL 1u
#define CLASS_NESTED 2u
#define CLASS_PRIM 3u

inline bool is_prim_kind(uint k) {
    return k == TK_INT || k == TK_UINT || k == TK_FLOAT || k == TK_BOOL || k == TK_CHAR || k == TK_PTR_CONST ||
           k == TK_PTR_MUT || k == TK_REF;
}

// Closure kind index (0 Fn, 1 FnMut, 2 FnOnce) of a closure type's argument list.
inline uint closure_kind(device const uint* pool, uint args) {
    uint len = pool[args - 1u];
    return len < 3u ? 3u : pool[args + len - 3u] - TY_INT0;
}

inline uint builtin_class(device const uint4* ents, device const uint* pool, uint lk, uint4 se, uint args) {
    uint kind = se.x;
    switch (lk) {
        case LK_POINTEE_SIZED: case LK_POINTEE: case LK_DISCR_KIND: case LK_DESTRUCT: return CLASS_TRIVIAL;
        case LK_META_SIZED:
            if (kind == TK_FOREIGN || kind == TK_PARAM || kind == TK_ALIAS_PROJ || kind == TK_INFER) return 0u;
            return CLASS_TRIVIAL;
        case LK_SIZED:
            switch (kind) {
                case TK_INT: case TK_UINT: case TK_FLOAT: case TK_BOOL: case TK_CHAR: case TK_NEVER: case TK_REF:
                case TK_REF_MUT: case TK_PTR_CONST: case TK_PTR_MUT: case TK_FN_DEF: case TK_FN_PTR: return CLASS_TRIVIAL;
                case TK_CLOSURE: case TK_ARRAY: case TK_TUPLE: case TK_ADT: return CLASS_NESTED;
                default: return 0u;
            }
        case LK_COPY: case LK_CLONE:
            switch (kind) {
                case TK_FN_DEF: case TK_FN_PTR: case TK_NEVER: return CLASS_TRIVIAL;
                case TK_TUPLE: case TK_CLOSURE: return CLASS_NESTED;
                default: return is_prim_kind(kind) ? CLASS_PRIM : 0u;
            }
        case LK_FN: case LK_FN_MUT: case LK_FN_ONCE: {
            if (kind == TK_FN_DEF) return CLASS_NESTED;
            if (kind == TK_FN_PTR) return (pool[se.y] & FNH_UNSAFE) != 0u ? 0u : CLASS_NESTED;
            if (kind == TK_CLOSURE) {
                uint ck = closure_kind(pool, se.z);
                bool ok = lk == LK_FN_ONCE ? ck <= 2u : (lk == LK_FN_MUT ? ck <= 1u : ck == 0u);
                return ok ? CLASS_NESTED : 0u;
            }
            return 0u;
        }
        case LK_TUPLE: return kind == TK_TUPLE ? CLASS_TRIVIAL : 0u;
        case LK_UNSIZE: {
            uint tgt = pool[args + 1u];
            uint4 te = ents[tgt];
            if (kind == TK_ARRAY && te.x == TK_SLICE) return CLASS_NESTED;
            if (te.x == TK_DYN && kind != TK_DYN && kind != TK_SLICE && kind != TK_STR) return CLASS_NESTED;
            if (te.x == TK_DYN && kind == TK_DYN) return CLASS_NESTED;
            if (kind == TK_ADT && te.x == TK_ADT && se.y == te.y) return CLASS_NESTED;
            return 0u;
        }
        default: return 0u;
    }
}

// Whether impl record `a` specializes `b` (b is on a's specialization parent chain).
inline bool specializes(device const uint* spec, uint a, uint b) {
    uint x = a;
    for (uint k = 0u; k < 8u; k++) {
        x = spec[x];
        if (x == NONE) return false;
        if (x == b) return true;
    }
    return false;
}

kernel void sv_step_trait(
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
    if ((k.x >> 24) != OP_TRAIT) return;
    if (gst2[g] == ST_NEW) gst2[g] = ST_ACTIVE;
    uint tr = k.x & 0xFFFFFFu, args = k.y, env = k.z;
    UCtx uc = { ents, pool };
    uint na = pool[args - 1u];
    uint self = pool[args];
    uint4 se = ents[self];
    uint lk = dx[tr].y;
    uint tflags = dy[tr].z;
    if (se.x == TK_INFER) { fin_imm(gres, gst2, g, RS_AMBIG, 0u); return; }
    if ((se.w & (TF_HAS_ERROR | TF_HAS_UNSUPPORTED)) != 0u && se.x == TK_ERROR) { fin_err(gres, gst2, g, WHY_UNSUPPORTED_TY); return; }
    if ((tflags & DYF_AUTO) != 0u) {
        gres[g] = uint4(RS_OK | (CAND_AUTO << RF_CAND_SHIFT) | RF_AUTO, 0u, 0u, 0u);
        gst2[g] = ST_DONE;
        return;
    }
    uint cand[MAXC];
    uint nc = 0u;
    bool over = false;
    // where-clauses
    if (env != 0u) {
        uint2 er = envs[env];
        for (uint c = er.x; c < er.x + er.y; c++) {
            uint4 cl = ecl[c];
            if (cl.x != 1u || cl.y != tr) continue;
            uint dummy[MAXP];
            if (unify_lists(uc, cl.z, args, dummy, true) != 0u) {
                if (nc < MAXC) cand[nc++] = (CAND_ENV << 28) | c; else over = true;
            }
        }
    }
    // builtin
    if (lk != 0u) {
        uint cls = builtin_class(ents, pool, lk, se, args);
        if (cls != 0u) {
            if (nc < MAXC) cand[nc++] = (CAND_BUILTIN << 28) | (cls << 12) | lk; else over = true;
        }
    }
    // object
    if (se.x == TK_DYN && pool[se.y] == tr) {
        uint dl = se.y;
        uint na2 = pool[dl + 1u];
        uint p = 2u + na2;
        uint nargs = pool[dl + p];
        bool same = (nargs + 1u == na);
        for (uint q = 0u; same && q < nargs; q++) same = (pool[dl + p + 1u + q] == pool[args + 1u + q]);
        if (same) { if (nc < MAXC) cand[nc++] = (CAND_OBJECT << 28); else over = true; }
    }
    // impls: the exact simplified type, then the blanket impls
    uint simp = simp_self(ents, pool, self);
    uint4 seg = tseg[tr];
    if (seg.x != NONE) {
        uint jlo = 0u, jhi = 0u;
        if (simp != 0xFFFFFFFFu) {
            jlo = tent_lower(tent, sp.n_tent, tr, simp);
            jhi = jlo;
            while (jhi < sp.n_tent && tent[jhi].x == tr && tent[jhi].y == simp && jhi - jlo < 2048u) jhi++;
            if (jhi - jlo >= 2048u) over = true;
        }
        for (uint pass = 0u; pass < 2u; pass++) {
            uint lo = pass == 0u ? jlo : seg.y;
            uint hi = pass == 0u ? jhi : seg.z;
            if (pass == 1u && seg.y == NONE) break;
            if (hi > lo + 2048u) { hi = lo + 2048u; over = true; }  // iteration budget: reported as WHY_CAPACITY
            for (uint j = lo; j < hi; j++) {
                uint rec = tent[j].z;
                uint4 r0 = irec0[rec];
                if ((r0.w & (IF_NEG | IF_ERROR)) != 0u) continue;
                uint binds[MAXP];
                for (uint q = 0u; q < MAXP; q++) binds[q] = UNSET;
                if (unify_lists(uc, irec1[rec].y, args, binds, false) != 0u) {
                    if (nc < MAXC) cand[nc++] = (CAND_IMPL << 28) | rec; else over = true;
                }
            }
        }
    }
    if (over) { fin_err(gres, gst2, g, WHY_CAPACITY); return; }
    if (nc == 0u) { fin_imm(gres, gst2, g, RS_NO, 0u); return; }

    // winnow: the static rules
    uint keep[MAXC];
    uint nenv = 0u, nobj = 0u, ntriv = 0u, nimpl = 0u;
    for (uint c = 0u; c < nc; c++) {
        keep[c] = 1u;
        uint kd = cand[c] >> 28;
        if (kd == CAND_ENV) nenv++;
        if (kd == CAND_OBJECT) nobj++;
        if (kd == CAND_IMPL) nimpl++;
        if (kd == CAND_BUILTIN && ((cand[c] >> 12) & 15u) == CLASS_TRIVIAL) ntriv++;
    }
    for (uint c = 0u; c < nc; c++) {
        uint kd = cand[c] >> 28;
        bool prim = kd == CAND_BUILTIN && ((cand[c] >> 12) & 15u) == CLASS_PRIM;
        if (nenv > 0u && kd != CAND_ENV) keep[c] = 0u;
        else if (nobj > 0u && kd == CAND_IMPL) keep[c] = 0u;
        else if (ntriv > 0u && (kd == CAND_IMPL || prim)) keep[c] = 0u;
        else if (prim && nimpl > 0u) keep[c] = 0u;
    }
    uint left = 0u, sel = NONE;
    for (uint c = 0u; c < nc; c++) if (keep[c] != 0u) { left++; if (sel == NONE) sel = cand[c]; }
    bool need_eval = left > 1u;
    uint binds[MAXP];
    uint flags = RF_LAZY;
    if (!need_eval) {
        uint kd = sel >> 28, pl = sel & 0xFFFFFFFu;
        flags |= kd << RF_CAND_SHIFT;
        if (kd != CAND_IMPL) {
            gres[g] = uint4(RS_OK | flags, pl, 0u, 0u);
            gst2[g] = ST_DONE;
            return;
        }
        uint np = dy[irec0[pl].x].x;
        if (np > MAXP) { fin_err(gres, gst2, g, WHY_MANY_PARAMS); return; }
        for (uint q = 0u; q < MAXP; q++) binds[q] = UNSET;
        uint u = unify_lists(uc, irec1[pl].y, args, binds, false);
        if (u == 2u) flags |= RF_BINDS;
        for (uint q = 0u; q < np; q++) if (binds[q] == UNSET) need_eval = true;
        if (!need_eval) {
            gres[g] = uint4(RS_OK | flags, pl, EMPTY_LIST, 0u);
            gst2[g] = ST_DONE;
            if (np != 0u) {
                for (uint q = 0u; q < np; q++) lsc[i * LW + q] = binds[q];
                lreq[i] = uint2(i * LW, np);
                mode[i] = M_LIST | M_DST(2u);
            }
            return;
        }
    }
    // Several candidates, or impl parameters that only the nested obligations can bind: evaluate each candidate.
    uint cst[MAXC], cbl[MAXC];
    bool pend = false, anyerr = false;
    for (uint c = 0u; c < nc; c++) {
        cst[c] = RS_NO;
        cbl[c] = 0u;
        if (keep[c] == 0u) continue;
        if ((cand[c] >> 28) != CAND_IMPL) { cst[c] = RS_OK; continue; }
        uint4 ck = uint4(key0(OP_CANDEVAL, 0u), g, cand[c], 0u);
        uint cg = find_goal(gk, gtab, sp, ck);
        if (cg == NONE) { push_req(rq, nreq, i, ck); pend = true; continue; }
        if (gst[cg] != ST_DONE) { pend = true; continue; }
        uint4 cr = gres[cg];
        cst[c] = rs_of(cr);
        cbl[c] = cr.y;
        if (cst[c] == RS_ERR) anyerr = true;
    }
    if (pend) return;
    if (anyerr) { fin_err(gres, gst2, g, WHY_CHILD); return; }
    uint alive[MAXC];
    for (uint c = 0u; c < nc; c++) alive[c] = (keep[c] != 0u && cst[c] != RS_NO) ? 1u : 0u;
    for (uint a = 0u; a < nc; a++) {
        if (alive[a] == 0u || (cand[a] >> 28) != CAND_IMPL) continue;
        for (uint b = 0u; b < nc; b++) {
            if (a == b || alive[b] == 0u || (cand[b] >> 28) != CAND_IMPL) continue;
            if (specializes(spec, cand[a] & 0xFFFFFFFu, cand[b] & 0xFFFFFFFu)) alive[b] = 0u;
        }
    }
    uint nal = 0u, w = NONE;
    for (uint c = 0u; c < nc; c++) if (alive[c] != 0u) { nal++; if (w == NONE) w = c; }
    if (nal == 0u) { fin_imm(gres, gst2, g, RS_NO, 0u); return; }
    if (nal > 1u) { fin_imm(gres, gst2, g, RS_AMBIG, 0u); return; }
    uint kd2 = cand[w] >> 28, pl2 = cand[w] & 0xFFFFFFFu;
    uint f2 = (kd2 << RF_CAND_SHIFT) | (cst[w] == RS_OK ? RF_EVAL : 0u);
    gres[g] = uint4(RS_OK | f2, pl2, kd2 == CAND_IMPL ? cbl[w] : 0u, 0u);
    gst2[g] = ST_DONE;
}
