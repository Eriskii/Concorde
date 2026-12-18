// The lowering rounds: every W node whose inputs (kids) are done computes its result.
//
// One round = `ty_step_a` (decides what each ready node needs: an immediate result, a list, a type), the list
// interning round, `ty_step_b` (patches the list id into the type request), the type interning round, `ty_finish`
// (writes the results). Positions of the requests are W indices, so ids do not depend on timing.
//
// tmode: 1 = type request ready, 2 / 3 = type request whose word `a` / `b` takes the list id, 4 = the result is a
// const made from the list, 5 = the result is the list id itself.


struct Lw {
    device uint* out;
    device uint4* treq;
    device uint2* lreq;
    device uint* lsc;
    device uint* tmode;
    uint slot;
    uint row_off;  // this node's row in `lsc`
};

// Results are applied by `ty_finish`, never in this dispatch: another thread reading `out` must see the same value
// whatever the timing, so a node completes in the same round every run. Immediate results (`tmode == 6`) live in
// `treq[slot].y` (`treq[slot].x == 0`, so `ty_insert` and `ty_step_b` ignore them).
TY_INLINE void set_out(thread Lw& s, uint v) {
    s.treq[s.slot] = uint4(0u, v, 0u, 0u);
    s.tmode[s.slot] = 6u;
}
TY_INLINE void req_type(thread Lw& s, uint kind, uint a, uint b, uint flags) {
    s.treq[s.slot] = uint4(kind, a, b, flags);
    s.tmode[s.slot] = 1u;
}
// A list request from `row`, with `mode` telling what to do with the list id.
TY_INLINE void req_list(thread Lw& s, uint n, uint mode) {
    s.lreq[s.slot] = uint2(s.row_off, n);
    s.tmode[s.slot] = mode;
}

// The const parameter named `sym` visible from `node` (its node, NONE if none): the generics of the enclosing owner
// and of its parent owner.
TY_INLINE uint find_const_param(
    device const uint* head, device const uint* parent, device const uint* size, device const uint* payload,
    uint node, uint sym, thread TyFuel* fu
) {
    uint owner = enclosing_owner(head, parent, node, fu);
    for (uint level = 0u; level < 2u && owner != NONE; level++) {  // fuel: bounded
        uint g = find_child(head, size, owner, K_GENERICS, fu);
        if (g != NONE) {
            uint c = g + 1u, end = g + size[g], f = 0u;
            while (c < end) {
                FUEL_STEP(fu, f, CONST_PARAM);
                if (kind_of(head[c]) == K_CONST_PARAM && payload[c] == sym) return c;
                c += size[c];
            }
        }
        owner = parent_owner(head, parent, owner);
    }
    return NONE;
}

// The W node of kid `i` of node `w`. A use site whose missing arguments have instances (`winst[w].y`, an offset; see
// `inst.metal`) reads them from the copies of their defaults, its kids from `dfirst` on.
TY_INLINE uint kid_node(device const uint* wkids, device const uint2* winst, uint w, uint kid0, uint i, uint dfirst) {
    uint t = w + wkids[kid0 + i];
    uint d = winst[w].y;
    return (d != NONE && i >= dfirst) ? t + d : t;
}

// The first kid of a use site that is a missing argument's default: a plain path's kids are [explicit.., defaults..]
// (`winfo.x` explicit), a trait ref's [self?, explicit.., defaults..] (`winfo.x` start, `winfo.y` explicit).
TY_INLINE uint first_default(uint op, uint4 info) {
    return (op == OP_BOUND || op == OP_TRAITREF) ? info.x + info.y : info.x;
}

// Inside a copy made for use site `u`: the argument for the template owner's parameter with index `k` (UNSET while it
// is not done). A plain path's kids are the arguments in order. For a trait ref, index 0 is `Self`, the bound's self
// type (self code `winfo.w`: 0 the first kid, 1 the parent type parameter, 2 the trait's `Self`), and parameter `k`
// is its kid `start + k - 1`.
TY_INLINE uint env_arg(
    device const uint4* wrec, device const uint4* winfo, device const uint* wkids, device const uint2* winst,
    device const uint* out, device const uint* parent, device const uint* pout, uint u, uint k
) {
    uint4 ru = wrec[u], iu = winfo[u];
    if (ru.w == OP_BOUND || ru.w == OP_TRAITREF) {
        if (k == 0u) {
            if (iu.w == 0u) return out[u + wkids[ru.y]];
            if (iu.w == 1u) return pout[parent[ru.x]];
            return iu.w == 2u ? TY_SELF_PARAM : TY_ERROR;
        }
        k = iu.x + k - 1u;
    }
    if (k >= ru.z) return TY_ERROR;
    return out[kid_node(wkids, winst, u, ru.y, k, first_default(ru.w, iu))];
}

kernel void ty_step_a(
    device const uint* head    [[buffer(0)]],
    device const uint* parent  [[buffer(1)]],
    device const uint* size    [[buffer(2)]],
    device const uint* payload [[buffer(3)]],
    device const uint4* wrec   [[buffer(4)]],
    device const uint4* winfo  [[buffer(5)]],
    device const uint* wkids   [[buffer(6)]],
    device const uint4* wleaf  [[buffer(7)]],
    device uint* out           [[buffer(8)]],
    device uint4* treq         [[buffer(9)]],
    device uint2* lreq         [[buffer(10)]],
    device uint* lsc           [[buffer(11)]],
    device uint* tmode         [[buffer(12)]],
    device const uint4* ents   [[buffer(13)]],
    device const uint* pool    [[buffer(14)]],
    device const uint* ppos    [[buffer(15)]],
    device const uint* pres    [[buffer(16)]],
    device const uint* pflags  [[buffer(17)]],
    device const uint4* d0     [[buffer(18)]],
    device const uint4* ginfo  [[buffer(19)]],
    device const uint* pout    [[buffer(20)]],
    device const uint* gident  [[buffer(21)]],
    device const uint* dof     [[buffer(22)]],
    device atomic_uint* status [[buffer(23)]],
    device const uint* active  [[buffer(25)]],
    device const uint* pidx    [[buffer(26)]],
    device const uint* wenv    [[buffer(27)]],
    device const uint2* winst  [[buffer(28)]],
    device const uint* wkaux   [[buffer(29)]],
    constant uint& n           [[buffer(24)]],
    device atomic_uint* fu_buf [[buffer(30)]],
    uint slot [[thread_position_in_grid]]
) {
    if (slot >= n) return;
    tmode[slot] = 0u;
    treq[slot] = uint4(0u, 0u, 0u, 0u);
    lreq[slot] = uint2(0u, NO_REQ);
    uint w = active[slot];
    if (out[w] != UNSET) return;
    TyFuel tf = ty_fuel_begin(fu_buf, TY_K_ty_step_a, TY_CAP_ty_step_a);
    thread TyFuel* fu = &tf;
    uint4 r = wrec[w];
    uint node = r.x, kid0 = r.y, nk = r.z, op = r.w;
    uint4 info = winfo[w];
    uint dfirst = first_default(op, info);
    uint kf = 0u;
    for (uint i = 0u, f = 0u; i < nk; i++) {
        FUEL_STEP(fu, f, READY);
        uint o = out[kid_node(wkids, winst, w, kid0, i, dfirst)];
        if (o == UNSET) return;
        kf |= elem_flags(ents, pool, o);
    }
    Lw s = {out, treq, lreq, lsc, tmode, slot, kid0 + ROW_SLACK * w};
    device uint* row = lsc + kid0 + ROW_SLACK * w;
    uint h = head[node];
    uint fl = flags_of(h);
    switch (op) {
        case OP_NEVER: set_out(s, TY_NEVER); break;
        case OP_INFER: set_out(s, TY_ERROR); break;
        case OP_UNSUPPORTED: {
            uint k = kind_of(h);
            uint reason = k == K_TY_DYN ? ERR_DYN : (k == K_TY_IMPL ? ERR_IMPL_TRAIT : ERR_MACRO);
            set_out(s, TY_ERR0 + reason);
            break;
        }
        case OP_ASSOC_SELF: {
            // `<Self as Trait<identity>>::Name<own params>` of an associated type of a trait.
            req_type(s, TK_ALIAS_PROJ, dof[node], gident[node], TF_HAS_PARAM | TF_HAS_PROJ);
            break;
        }
        case OP_DYN: {
            // `dyn Principal<Args, Item = T> + Auto..`: list [principal | NONE, #autos, autos.., #args, args.., #bindings,
            // (assoc item, term).. ] with autos sorted by def and bindings by (item, term).
            uint principal = NONE, plist = 0u, na = 0u, nb = 0u;
            uint autos[8], bi[8], bt[8];
            bool bad = false;
            for (uint i = 0u, f = 0u; i < nk; i++) {
                FUEL_STEP(fu, f, DYN_KIDS);
                uint ax = wkaux[kid0 + i], kd = ax >> 28, pl = ax & 0x07FFFFFFu;
                uint o = out[w + wkids[kid0 + i]];
                if (kd == 1u) {
                    if ((ax >> 27 & 1u) != 0u) { if (na < 8u) autos[na++] = pl; else bad = true; }
                    else if (principal == NONE) { principal = pl; plist = o; }
                } else if (kd == 2u || kd == 3u) {
                    if (nb < 8u) { bi[nb] = pl; bt[nb] = (kd == 3u) ? TY_UNIT : o; nb++; } else bad = true;
                }
            }
            // Insertion sorts of at most 8 elements.
            for (uint i = 1u; i < na; i++) {  // fuel: bounded (na <= 8)
                uint v = autos[i], j = i;
                while (j > 0u && autos[j - 1u] > v) { autos[j] = autos[j - 1u]; j--; }  // fuel: bounded (j <= 8)
                autos[j] = v;
            }
            for (uint i = 1u; i < nb; i++) {  // fuel: bounded (nb <= 8)
                uint vi = bi[i], vt = bt[i], j = i;
                while (j > 0u && (bi[j - 1u] > vi || (bi[j - 1u] == vi && bt[j - 1u] > vt))) {  // fuel: bounded (j <= 8)
                    bi[j] = bi[j - 1u];
                    bt[j] = bt[j - 1u];
                    j--;
                }
                bi[j] = vi; bt[j] = vt;
            }
            uint nargs = (principal != NONE && plist != 0u && plist != UNSET) ? pool[plist - 1u] - 1u : 0u;
            uint total = 4u + na + nargs + 2u * nb;
            if (bad || total > nk + ROW_SLACK) { set_out(s, TY_ERR0 + ERR_DYN); break; }
            uint q = 0u, af = 0u;
            row[q++] = principal;
            row[q++] = na;
            for (uint i = 0u; i < na; i++) row[q++] = autos[i];  // fuel: bounded (na <= 8)
            row[q++] = nargs;
            for (uint i = 0u, f = 0u; i < nargs; i++) {
                FUEL_STEP(fu, f, DYN_PRINCIPAL_ARGS);
                uint v = pool[plist + 1u + i];
                row[q++] = v;
                af |= elem_flags(ents, pool, v);
            }
            row[q++] = nb;
            for (uint i = 0u; i < nb; i++) {  // fuel: bounded (nb <= 8)
                row[q++] = bi[i];
                row[q++] = bt[i];
                af |= elem_flags(ents, pool, bt[i]);
            }
            treq[slot] = uint4(TK_DYN, 0u, wleaf[w].w, af);
            req_list(s, total, 2u);
            break;
        }
        case OP_PAREN: set_out(s, out[w + wkids[kid0]]); break;
        case OP_REF: {
            uint t = out[w + wkids[kid0]];
            req_type(s, (fl & A_F_PTR_MUT) != 0u ? TK_REF_MUT : TK_REF, t, 0u, kf);
            break;
        }
        case OP_PTR: {
            uint t = out[w + wkids[kid0]];
            req_type(s, (fl & A_F_PTR_MUT) != 0u ? TK_PTR_MUT : TK_PTR_CONST, t, 0u, kf);
            break;
        }
        case OP_SLICE: {
            uint t = out[w + wkids[kid0]];
            req_type(s, TK_SLICE, t, 0u, kf);
            break;
        }
        case OP_TUPLE: case OP_PAREN_SEG: {
            if (nk == 0u) { set_out(s, TY_UNIT); break; }
            for (uint i = 0u, f = 0u; i < nk; i++) {
                FUEL_STEP(fu, f, TUPLE);
                row[i] = out[w + wkids[kid0 + i]];
            }
            treq[slot] = uint4(TK_TUPLE, 0u, 0u, kf);
            req_list(s, nk, 2u);
            break;
        }
        case OP_ARRAY: {
            if (nk != 2u) { set_out(s, TY_ERROR); break; }
            uint elem = out[w + wkids[kid0]];
            uint len = out[w + wkids[kid0 + 1u]];
            req_type(s, TK_ARRAY, elem, len & ~CONST_TAG, kf);
            break;
        }
        case OP_FN_PTR: case OP_SIG: {
            bool sig = (op == OP_SIG);
            uint n_in = sig ? info.x : (nk - (((fl & A_F_HAS_RET) != 0u && nk > 0u) ? 1u : 0u));
            bool has_ret = sig ? (info.y != 0u) : ((fl & A_F_HAS_RET) != 0u && nk > 0u);
            uint4 leaf = wleaf[w];
            row[0] = leaf.x;
            for (uint i = 0u, f = 0u; i < n_in; i++) {
                FUEL_STEP(fu, f, FN_INPUTS);
                row[1u + i] = out[w + wkids[kid0 + i]];
            }
            row[1u + n_in] = has_ret ? out[w + wkids[kid0 + n_in]] : TY_UNIT;
            if (sig && leaf.y != 0u) row[1u + n_in] = TY_ERR0 + ERR_ASYNC;
            // `b`: the binder signature (`binder.metal`; 0 for a fn signature and a pointer binding no region).
            treq[slot] = uint4(TK_FN_PTR, 0u, leaf.w, kf | (leaf.y != 0u && sig ? (TF_HAS_ERROR | TF_HAS_UNSUPPORTED) : 0u));
            req_list(s, n_in + 2u, 2u);
            break;
        }
        case OP_SELF_PARAM: {
            if ((fl & A_F_TYPED) != 0u) { set_out(s, out[w + wkids[kid0]]); break; }
            uint self_ty = (info.y == 1u) ? TY_SELF_PARAM : out[w + wkids[kid0]];
            if ((fl & A_F_REF) != 0u) {
                req_type(s, (fl & A_F_SELF_MUT) != 0u ? TK_REF_MUT : TK_REF, self_ty, 0u, elem_flags(ents, pool, self_ty));
            } else {
                set_out(s, self_ty);
            }
            break;
        }
        case OP_ARRAY_LEN: case OP_CONST_ARG: {
            uint4 leaf = wleaf[w];
            if (leaf.x == 1u) {
                row[0] = CK_VALUE; row[1] = TY_UINT0 + 5u; row[2] = leaf.y; row[3] = leaf.z;
                req_list(s, 4u, 4u);
            } else if (leaf.x == 4u) {
                row[0] = CK_VALUE; row[1] = TY_BOOL; row[2] = leaf.y; row[3] = 0u;
                req_list(s, 4u, 4u);
            } else if (leaf.x == 5u) {
                row[0] = CK_VALUE; row[1] = TY_UINT0 + 4u; row[2] = leaf.y; row[3] = leaf.z; row[4] = leaf.z; row[5] = leaf.w;
                req_list(s, 6u, 4u);
            } else {
                uint pn = (leaf.x == 2u) ? find_const_param(head, parent, size, payload, node, leaf.y, fu) : NONE;
                uint c = UNSET;
                if (pn != NONE) {
                    // Inside a copy of a default made for a use site (`inst.metal`; `T = [u8; N]` used as `Foo<4>`):
                    // the use site's argument for that parameter; else the parameter itself.
                    uint e = wenv[w];
                    c = (e == 0u) ? pout[pn] : env_arg(wrec, winfo, wkids, winst, out, parent, pout, e - 1u, pidx[pn]);
                    if (c == UNSET) break;
                }
                if (pn != NONE) {
                    set_out(s, c);
                } else {
                    row[0] = CK_ERROR; row[1] = ERR_CONST_EXPR; row[2] = 0u; row[3] = 0u;
                    req_list(s, 4u, 4u);
                }
            }
            break;
        }
        case OP_TRAITREF: case OP_BOUND: {
            // [Self, explicit args..., defaults...]; kids = [self?, explicit..., defaults...]
            if (info.z != 0u) { set_out(s, 0u); break; }
            uint self_ty = TY_ERROR;
            uint first = info.x;
            if (info.w == 0u) self_ty = out[w + wkids[kid0]];
            else if (info.w == 1u) self_ty = pout[parent[node]];
            else if (info.w == 2u) self_ty = TY_SELF_PARAM;
            uint total = 1u + (nk - first);
            bool copies = winst[w].y != NONE;
            row[0] = self_ty;
            for (uint i = first, f = 0u; i < nk; i++) {
                FUEL_STEP(fu, f, TRAIT_ARGS);
                uint v = out[kid_node(wkids, winst, w, kid0, i, dfirst)];
                // Without instances of the defaults, a default that is exactly `Self` (`Rhs = Self`) takes the self
                // type and one that mentions a parameter speaks of the trait's own parameters.
                if (!copies && i >= dfirst && v == TY_SELF_PARAM) v = self_ty;
                else if (!copies && i >= dfirst && (elem_flags(ents, pool, v) & TF_HAS_PARAM) != 0u) v = TY_ERR0 + ERR_DEFAULT_PARAMS;
                row[1u + i - first] = v;
            }
            req_list(s, total, 5u);
            break;
        }
        case OP_PATH: {
            uint p = ppos[node];
            uint res = (p == NONE) ? 0u : pres[p];
            uint pf = (p == NONE) ? 0u : pflags[p];
            uint rest = pf & PF_REST_MASK;
            uint mode = info.x >> 28;
            if (mode == 0u && (res == 0u || res_class(res) == RC_ERR || (pf & PF_UNRESOLVED) != 0u)) { set_out(s, TY_ERROR); break; }
            uint cls = res_class(res);
            uint pay = res_payload(res);
            if (info.z == 8u) {
                // A bare trait object (`bare_trait_kids`): the DYN list of OP_DYN with this trait as the principal, no
                // auto traits; kids = the trait's `info.y` arguments, then the binding terms.
                uint nargs = info.y, nb = 0u, af = 0u;
                uint bi[8], bt[8];
                bool bad = nargs > nk;
                for (uint i = nargs, f = 0u; i < nk && !bad; i++) {
                    FUEL_STEP(fu, f, DYN_KIDS);
                    uint ax = wkaux[kid0 + i], kd = ax >> 28;
                    if (kd != 2u && kd != 3u) continue;
                    if (nb == 8u) { bad = true; break; }
                    bi[nb] = ax & 0x07FFFFFFu;
                    bt[nb] = (kd == 3u) ? TY_UNIT : out[w + wkids[kid0 + i]];
                    nb++;
                }
                for (uint i = 1u; i < nb; i++) {  // fuel: bounded (nb <= 8)
                    uint vi = bi[i], vt = bt[i], j = i;
                    while (j > 0u && (bi[j - 1u] > vi || (bi[j - 1u] == vi && bt[j - 1u] > vt))) {  // fuel: bounded (j <= 8)
                        bi[j] = bi[j - 1u];
                        bt[j] = bt[j - 1u];
                        j--;
                    }
                    bi[j] = vi; bt[j] = vt;
                }
                uint total = 4u + nargs + 2u * nb;
                if (bad || total + 1u > nk + ROW_SLACK) { set_out(s, TY_ERR0 + ERR_DYN); break; }
                // An auto trait alone (`Box<Send>`) is an object with no principal.
                bool au = (flags_of(head[d0[pay].x]) & A_F_AUTO) != 0u;
                uint q = 0u;
                row[q++] = au ? NONE : pay;
                row[q++] = au ? 1u : 0u;
                if (au) { row[q++] = pay; total++; }
                row[q++] = nargs;
                for (uint i = 0u, f = 0u; i < nargs; i++) {
                    FUEL_STEP(fu, f, DYN_PRINCIPAL_ARGS);
                    uint v = out[w + wkids[kid0 + i]];
                    row[q++] = v;
                    af |= elem_flags(ents, pool, v);
                }
                row[q++] = nb;
                for (uint i = 0u; i < nb; i++) {  // fuel: bounded (nb <= 8)
                    row[q++] = bi[i];
                    row[q++] = bt[i];
                    af |= elem_flags(ents, pool, bt[i]);
                }
                treq[slot] = uint4(TK_DYN, 0u, wleaf[w].w, af);
                req_list(s, total, 2u);
                break;
            }
            if (info.z == 7u) {
                // An alias with parameters: the result of the copy of its body made for this use.
                uint ir = winst[w].x;
                if (ir == NONE) { set_out(s, TY_ERR0 + ERR_ALIAS_PARAMS); break; }
                uint o = out[ir];
                if (o == UNSET) break;
                set_out(s, o);
                break;
            }
            if (info.z != 0u) {
                // 1 missing default, 3 unresolved, 4 alias without type, 5 unsupported form, 6 no bound provides the name
                set_out(s, info.z >= 5u ? (TY_ERR0 + ERR_ASSOC_SHORTHAND) : TY_ERROR);
                break;
            }
            if (mode != 0u) {
                // `<T as Tr>::Name`, `P::Name`, `Self::Name`: an alias type from the trait ref that leads to the item.
                // The ref's arguments are read where they are, each by a walk back through the hops (`shorthand.rs`,
                // the CPU twin), so a ref has any number of them (arrays of 16 lost the rest without a word).
                uint an_t = info.x & 0xFFu, nh = (info.x >> 8) & 0xFFu, an_g = (info.x >> 16) & 0xFFFu;
                uint n0 = 0u, kp = 0u, qself = 0u, list = 0u;
                if (mode == 1u || mode == 2u) {
                    uint own_t = ginfo[d0[info.w].x].x;
                    qself = out[w + wkids[kid0]];
                    n0 = own_t;
                    kp = own_t;
                } else {
                    if (mode == 4u) {
                        list = gident[d0[info.w].x];
                    } else {
                        list = out[w + wkids[kid0]];
                        kp = 1u;
                    }
                    if (list == 0u || list == UNSET) { set_out(s, TY_ERR0 + ERR_ASSOC_SHORTHAND); break; }
                    n0 = pool[list - 1u];
                }
                uint e = wenv[w], u = NONE, nu = 0u;
                if (e != 0u && mode >= 3u) {
                    // Inside a copy of an alias body: the bound's trait ref speaks of the alias's parameters, which
                    // stand for the arguments of the use site (all of them done before the ref is read).
                    u = e - 1u;
                    nu = wrec[u].z;
                    if (wrec[u].w == OP_BOUND || wrec[u].w == OP_TRAITREF) nu = 1u + nu - winfo[u].x;
                    bool waiting = false;
                    for (uint i = 0u, f = 0u; i < nu; i++) {
                        FUEL_STEP(fu, f, PROJ_ENV);
                        if (env_arg(wrec, winfo, wkids, winst, out, parent, pout, u, i) == UNSET) { waiting = true; break; }
                    }
                    if (waiting) break;
                }
                bool bad = false;
                uint nfin = n0, hk = kid0 + kp;
                for (uint hop = 0u, fh = 0u; hop < nh; hop++) {
                    FUEL_STEP(fu, fh, PROJ_HOPS);
                    uint hl = out[w + wkids[hk + hop]];
                    if (hl == 0u || hl == UNSET) { bad = true; break; }
                    nfin = pool[hl - 1u];
                }
                kp += nh;
                uint total = nfin + an_g;
                if (bad || total > nk + ROW_SLACK + shorthand_pad(d0, ginfo, info, nk)) {
                    atomic_fetch_or_explicit(&status[0], 2u, memory_order_relaxed);
                    set_out(s, TY_ERR0 + ERR_ASSOC_SHORTHAND);
                    break;
                }
                uint af = 0u;
                for (uint i = 0u, f = 0u; i < nfin; i++) {
                    FUEL_STEP(fu, f, PROJ_ARGS);
                    // Back through the hops (a hop's list speaks of the sub-trait's parameters, `Self` at 0) to the
                    // argument of the starting ref that argument `i` is, or what a hop writes there itself.
                    uint idx = i, v = NONE;
                    for (uint h = nh, fb = 0u; h > 0u; h--) {
                        FUEL_STEP(fu, fb, PROJ_BACK);
                        if (idx == 0u) continue;
                        uint nb = (h == 1u) ? n0 : pool[out[w + wkids[hk + h - 2u]] - 1u];
                        uint a = pool[out[w + wkids[hk + h - 1u]] + idx];
                        uint k = hop_param(ents, pool, a);
                        if (k == NONE) { v = hop_other(ents, a); break; }
                        if (k >= nb) { v = TY_ERROR; break; }
                        idx = k;
                    }
                    if (v == NONE) {
                        if (mode == 1u || mode == 2u) {
                            v = idx == 0u ? qself : out[w + wkids[kid0 + idx]];
                            if (idx > an_t && v == TY_SELF_PARAM) v = qself;
                        } else {
                            v = pool[list + idx];
                            if (u != NONE) {
                                uint k = hop_param(ents, pool, v);
                                v = k == NONE ? hop_other(ents, v)
                                              : (k < nu ? env_arg(wrec, winfo, wkids, winst, out, parent, pout, u, k)
                                                        : TY_ERROR);
                            }
                        }
                    }
                    row[i] = v;
                    af |= elem_flags(ents, pool, v);
                }
                for (uint i = 0u, f = 0u; i < an_g; i++) {
                    FUEL_STEP(fu, f, PROJ_OWN_ARGS);
                    uint v = out[w + wkids[kid0 + kp + i]];
                    row[nfin + i] = v;
                    af |= elem_flags(ents, pool, v);
                }
                treq[slot] = uint4(TK_ALIAS_PROJ, info.y, 0u, af | TF_HAS_PROJ);
                req_list(s, total, 3u);
                break;
            }
            if (rest != 0u || (fl & A_F_QSELF) != 0u) { set_out(s, TY_ERR0 + ERR_ASSOC_SHORTHAND); break; }
            if (cls == RC_PRIM) { set_out(s, prim_ty(pay)); break; }
            if (cls == RC_SELF_TY_PARAM) {
                // Inside a copy of a trait's defaults made for a bound: the bound's self type.
                uint e = wenv[w];
                uint so = TY_SELF_PARAM;
                if (e != 0u && (wrec[e - 1u].w == OP_BOUND || wrec[e - 1u].w == OP_TRAITREF)) {
                    so = env_arg(wrec, winfo, wkids, winst, out, parent, pout, e - 1u, 0u);
                    if (so == UNSET) break;
                }
                set_out(s, so);
                break;
            }
            if (cls == RC_SELF_TY_ALIAS) {
                uint4 di = d0[pay];
                if ((di.y & 0xFFu) == DK_IMPL) { set_out(s, out[w + wkids[kid0 + nk - 1u]]); break; }
                uint gi = gident[di.x];
                uint4 gg = ginfo[di.x];
                req_type(s, TK_ADT, pay, gi, gg.z != 0u ? TF_HAS_PARAM : 0u);
                break;
            }
            if (cls != RC_DEF) { set_out(s, TY_ERROR); break; }
            uint4 di = d0[pay];
            uint dk = di.y & 0xFFu;
            if (dk == DK_STRUCT || dk == DK_UNION || dk == DK_ENUM) {
                uint own = ginfo[di.x].x;
                uint an = info.x;
                if (an > own || nk != own) { set_out(s, TY_ERROR); break; }
                // Defaults that mention a parameter speak of the ADT's own parameters unless they have instances.
                uint df = 0u;
                for (uint i = an, f = 0u; i < nk; i++) {
                    FUEL_STEP(fu, f, ADT_DEFAULTS);
                    df |= elem_flags(ents, pool, out[kid_node(wkids, winst, w, kid0, i, dfirst)]);
                }
                if ((df & TF_HAS_PARAM) != 0u && winst[w].y == NONE) {
                    set_out(s, TY_ERR0 + ERR_DEFAULT_PARAMS);
                    break;
                }
                if (nk == 0u) { req_type(s, TK_ADT, pay, EMPTY_LIST, 0u); break; }
                for (uint i = 0u, f = 0u; i < nk; i++) {
                    FUEL_STEP(fu, f, ADT_ARGS);
                    row[i] = out[kid_node(wkids, winst, w, kid0, i, dfirst)];
                }
                treq[slot] = uint4(TK_ADT, pay, 0u, kf);
                req_list(s, nk, 3u);
            } else if (dk == DK_TY_ALIAS) {
                set_out(s, out[w + wkids[kid0 + nk - 1u]]);
            } else if (dk == DK_TY_PARAM || dk == DK_CONST_PARAM) {
                uint e = wenv[w];
                if (e == 0u) { set_out(s, pout[di.x]); break; }
                // Inside a copy: the argument of the use site that created it.
                uint ao = env_arg(wrec, winfo, wkids, winst, out, parent, pout, e - 1u, pidx[di.x]);
                if (ao == UNSET) break;
                set_out(s, ao);
            } else if (dk == DK_FOREIGN_TY) {
                req_type(s, TK_FOREIGN, pay, 0u, 0u);
            } else {
                set_out(s, TY_ERROR);
            }
            break;
        }
        default:
            set_out(s, TY_ERROR);
            break;
    }
}

kernel void ty_step_b(
    device const uint* tmode [[buffer(0)]],
    device const uint* lres  [[buffer(1)]],
    device uint4* treq       [[buffer(2)]],
    constant uint& n         [[buffer(3)]],
    uint w [[thread_position_in_grid]]
) {
    if (w >= n) return;
    uint m = tmode[w];
    if (m == 2u) treq[w].y = lres[w];
    else if (m == 3u) treq[w].z = lres[w];
}

kernel void ty_finish(
    device const uint* tmode  [[buffer(0)]],
    device const uint* tres   [[buffer(1)]],
    device const uint* lres   [[buffer(2)]],
    device uint* out          [[buffer(3)]],
    constant uint& n          [[buffer(4)]],
    device const uint4* treq  [[buffer(5)]],
    device const uint* active [[buffer(6)]],
    device uint* still        [[buffer(7)]],
    uint slot [[thread_position_in_grid]]
) {
    if (slot >= n) return;
    uint m = tmode[slot];
    uint w = active[slot];
    still[slot] = (m == 0u && out[w] == UNSET) ? 1u : 0u;
    if (m == 0u) return;
    if (m == 6u) out[w] = treq[slot].y;
    else if (m <= 3u) out[w] = tres[slot];
    else if (m == 4u) out[w] = CONST_TAG | lres[slot];
    else out[w] = lres[slot];
}

// status[1] = number of W nodes still without a result (already tracked in `cact[0]`).
kernel void ty_unset_count(
    device const uint* cact [[buffer(0)]],
    device uint* status     [[buffer(1)]],
    uint i [[thread_position_in_grid]]
) {
    if (i == 0u) status[1] = cact[0];
}
