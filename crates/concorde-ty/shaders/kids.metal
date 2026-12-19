// Each W node's inputs ("kids"): other W nodes whose results it needs, stored in `wkids` as the signed distance
// `kid - w`. `winfo[w] = (x, y, z, w)` carries what the node's op needs to interpret its kids; for paths the shorthand
// plan (which bound provides an associated type, through which supertraits) is computed here from resolver tables.
//
// OP_PATH `info`: z = 0 ok, else an error (1 missing default, 3 unresolved, 4 alias without a type, 5 unsupported
// form, 6 no bound provides the name) or 7 (alias with parameters: a use site that gets an instance) or 8 (a bare trait
// object, `bare_trait_kids`). For a plain path x = explicit args (kids [explicit..,
// defaults..]). For a type-relative or qualified path x = an_t | nh << 8 | an_g << 16 | mode << 28, y = the assoc
// item, kids = [qself or candidate W, trait args.., defaults.., hops.., gat args..] with modes: 1 `<T as Tr>::Name`,
// 2 `<T as Tr>::Name` found in a supertrait, 3 `P::Name` through a bound of parameter P, 4 `Self::Name` in a trait,
// 5 `Self::Name` in a trait impl.
// OP_BOUND `info`: x = start of the explicit args in kids, y = explicit arg count, z = error, w = self code (0 the
// first kid, 1 the parent type parameter, 2 `Self` of the trait, 4 none).

struct KidCtx {
    uint sym_output;
    device const uint* head;
    device const uint* parent;
    device const uint* size;
    device const uint* payload;
    device const uint* wpos;
    device const uint* ppos;
    device const uint* pres;
    device const uint* pflags;
    device const uint4* ginfo;
    NameTab nt;
};

// The i-th explicit type/const parameter of an owner.
TY_INLINE uint param_node(device const uint* head, device const uint* size, uint owner, uint i, thread TyFuel* fu) {
    uint g = find_child(head, size, owner, K_GENERICS, fu);
    if (g == NONE) return NONE;
    uint c = g + 1u, end = g + size[g], r = 0u, f = 0u;
    while (c < end) {
        FUEL_STEP(fu, f, PARAM_NODE);
        uint ck = kind_of(head[c]);
        if (ck == K_TYPE_PARAM || ck == K_CONST_PARAM) {
            if (r == i) return c;
            r++;
        }
        c += size[c];
    }
    return NONE;
}

// The default type or const of a parameter node, or NONE.
TY_INLINE uint default_node(device const uint* head, device const uint* size, uint param, thread TyFuel* fu) {
    if ((flags_of(head[param]) & A_F_HAS_DEFAULT) == 0u) return NONE;
    return last_child(head, size, param, fu);
}

TY_INLINE uint kid_w(thread const KidCtx& c, uint node) { return node == NONE ? NONE : c.wpos[node]; }

struct Kids {
    device uint* out;
    uint at;
    uint n;
    bool emit;
    uint cap;
    device uint* aux;  // per kid entry: extra word (dyn types: what the kid is)
};
TY_INLINE void push_kid_aux(thread Kids& k, uint w, uint kw, uint aux) {
    if (k.emit && k.at + k.n < k.cap) {
        k.out[k.at + k.n] = kw - w;
        k.aux[k.at + k.n] = aux;
    }
    k.n++;
}
TY_INLINE void push_kid(thread Kids& k, uint w, uint kw) { push_kid_aux(k, w, kw, 0u); }

// The self type node of an impl: the type child after the trait path (or the first one for inherent impls).
TY_INLINE uint impl_self_node(device const uint* head, device const uint* size, uint impl_, thread TyFuel* fu) {
    uint c = impl_ + 1u, end = impl_ + size[impl_];
    uint want = ((flags_of(head[impl_]) & A_F_TRAIT) != 0u) ? 1u : 0u, nty = 0u, f = 0u;
    while (c < end) {
        FUEL_STEP(fu, f, IMPL_SELF);
        if (is_ty_kind(kind_of(head[c]))) {
            if (nty == want) return c;
            nty++;
        }
        c += size[c];
    }
    return NONE;
}

// Pushes the W kids among the generic arguments of path segment `seg`; returns how many.
TY_INLINE uint push_seg_args(thread const KidCtx& c, thread Kids& k, uint w, uint seg) {
    uint cnt = 0u, f = 0u;
    uint a = seg + 1u, aend = seg + c.size[seg];
    while (a < aend) {
        FUEL_STEP(c.nt.fu, f, SEG_ARGS);
        uint ak = kind_of(c.head[a]);
        uint kw = kid_w(c, a);
        if (kw != NONE && (is_ty_kind(ak) || ak == K_CONST_ARG)) { push_kid(k, w, kw); cnt++; }
        a += c.size[a];
    }
    return cnt;
}

// Pushes the default of each missing explicit parameter of trait/adt item `dn` (own count `own` including `Self` when
// `skip_self`), parameters `an..`. Returns false if one has no default.
TY_INLINE bool push_defaults(thread const KidCtx& c, thread Kids& k, uint w, uint dn, uint own, uint an) {
    for (uint i = an, f = 0u; i < own; i++) {
        FUEL_STEP(c.nt.fu, f, DEFAULTS);
        uint pn = param_node(c.head, c.size, dn, i, c.nt.fu);
        uint dflt = (pn == NONE) ? NONE : default_node(c.head, c.size, pn, c.nt.fu);
        uint kw = kid_w(c, dflt);
        if (kw == NONE) return false;
        push_kid(k, w, kw);
    }
    return true;
}

// The n-th PATH_SEG child at or after `first`.
TY_INLINE uint nth_seg(thread const KidCtx& c, uint first, uint end, uint n) {
    uint s = first;
    for (uint j = 0u, f = 0u; j < n && s < end; j++) {
        FUEL_STEP(c.nt.fu, f, NTH_SEG);
        s += c.size[s];
    }
    return s < end ? s : NONE;
}

// A type path naming a trait `td` (last segment `seg`): a trait object without `dyn` (editions 2015 and 2018, rustc's
// `TraitObjectSyntax::None`; later editions reject it). info = (0, the trait's argument count, 8, 0); kids = its
// arguments (the explicit ones, then the defaults of the missing ones; the `Fn(A, B) -> R` sugar: the tuple of the
// inputs), then one term per associated type binding with OP_DYN's aux words (2 = a binding, 3 = a binding to `()`).
TY_INLINE uint4 bare_trait_kids(thread const KidCtx& c, uint w, uint seg, uint td, thread Kids& k) {
    uint4 info = uint4(0u, 0u, 8u, 0u);
    if (seg == NONE || kind_of(c.head[seg]) != K_PATH_SEG) { info.z = 3u; return info; }
    uint hops[3];
    uint nh = 0u;
    if ((flags_of(c.head[seg]) & A_F_PAREN_ARGS) != 0u) {
        uint kw = kid_w(c, seg);
        if (kw == NONE) { info.z = 3u; return info; }
        push_kid(k, w, kw);
        info.y = 1u;
        uint item = find_assoc(c.head, c.size, c.ppos, c.pres, c.pflags, c.nt, td, c.sym_output, hops, nh);
        uint ret = ((flags_of(c.head[seg]) & A_F_HAS_RET) != 0u) ? last_child(c.head, c.size, seg, c.nt.fu) : NONE;
        if (item != NONE) {
            if (ret != NONE && kid_w(c, ret) != NONE) push_kid_aux(k, w, kid_w(c, ret), (2u << 28) | item);
            else push_kid_aux(k, w, kw, (3u << 28) | item);
        }
        return info;
    }
    uint tn = c.nt.d0[td].x;
    uint own = c.ginfo[tn].x - 1u;
    uint an = push_seg_args(c, k, w, seg);
    if (an > own || !push_defaults(c, k, w, tn, own, an)) { info.z = 1u; return info; }
    info.y = own;
    uint a = seg + 1u, aend = seg + c.size[seg], fa = 0u;
    while (a < aend) {
        FUEL_STEP(c.nt.fu, fa, DYN_ARGS);
        if (kind_of(c.head[a]) == K_ASSOC_BINDING && (flags_of(c.head[a]) & A_F_ASSOC_BOUND) == 0u) {
            uint item = find_assoc(c.head, c.size, c.ppos, c.pres, c.pflags, c.nt, td, c.payload[a], hops, nh);
            uint x = a + 1u, xend = a + c.size[a], term = NONE, fx = 0u;
            while (x < xend && term == NONE) {
                FUEL_STEP(c.nt.fu, fx, DYN_TERM);
                uint xk = kind_of(c.head[x]);
                if (is_ty_kind(xk) || xk == K_CONST_ARG) term = x;
                x += c.size[x];
            }
            if (item != NONE && kid_w(c, term) != NONE) push_kid_aux(k, w, kid_w(c, term), (2u << 28) | item);
        }
        a += c.size[a];
    }
    return info;
}

TY_INLINE uint4 path_kids(thread const KidCtx& c, uint w, uint node, thread Kids& k) {
    uint4 info = uint4(0u, 0u, 0u, 0u);
    uint h = c.head[node];
    uint end = node + c.size[node];
    uint p = c.ppos[node];
    if (p == NONE) { info.z = 3u; return info; }
    uint res = c.pres[p];
    uint rest = c.pflags[p] & PF_REST_MASK;
    uint ch = node + 1u;
    bool qself = (flags_of(h) & A_F_QSELF) != 0u;
    uint qnode = NONE;
    uint qkid = NONE;
    if (qself && ch < end) {
        qnode = ch;
        qkid = kid_w(c, ch);
        ch += c.size[ch];
    }
    uint nseg = 0u;
    for (uint s = ch, f = 0u; s < end; s += c.size[s]) {
        FUEL_STEP(c.nt.fu, f, NSEG);
        nseg++;
    }
    uint cls = res_class(res);
    uint pay = res_payload(res);
    if (!qself && rest == 0u) {
        uint seg = nth_seg(c, ch, end, nseg - 1u);
        if (cls == RC_DEF && (c.nt.d0[pay].y & 0xFFu) == DK_TRAIT) return bare_trait_kids(c, w, seg, pay, k);
        info.x = (seg == NONE) ? 0u : push_seg_args(c, k, w, seg);
        if (cls == RC_SELF_TY_ALIAS) {
            uint4 di = c.nt.d0[pay];
            if ((di.y & 0xFFu) == DK_IMPL) {
                uint kw = kid_w(c, impl_self_node(c.head, c.size, di.x, c.nt.fu));
                if (kw == NONE) info.z = 1u; else push_kid(k, w, kw);
            }
        } else if (cls == RC_DEF) {
            uint4 di = c.nt.d0[pay];
            uint dk = di.y & 0xFFu;
            uint dn = di.x;
            if (dk == DK_STRUCT || dk == DK_UNION || dk == DK_ENUM) {
                if (!push_defaults(c, k, w, dn, c.ginfo[dn].x, info.x)) info.z = 1u;
            } else if (dk == DK_TY_ALIAS) {
                if (c.ginfo[dn].x != 0u) {
                    // An alias with parameters: its body is instantiated per use (see `inst.metal`); the kids are the
                    // explicit arguments and the defaults of the missing ones.
                    info.z = 7u;
                    if (info.x > c.ginfo[dn].x || !push_defaults(c, k, w, dn, c.ginfo[dn].x, info.x)) info.z = 1u;
                } else {
                    uint ch2 = dn + 1u, e2 = dn + c.size[dn], body = NONE, f = 0u;
                    while (ch2 < e2) {
                        FUEL_STEP(c.nt.fu, f, ALIAS_BODY);
                        if (is_ty_kind(kind_of(c.head[ch2]))) body = ch2;
                        ch2 += c.size[ch2];
                    }
                    uint kw = kid_w(c, body);
                    if (kw == NONE) info.z = 4u; else push_kid(k, w, kw);
                }
            }
        }
        return info;
    }
    // Type-relative and qualified paths: find the associated item and the bounds that lead to it.
    uint hops[3];
    uint nh = 0u, item = NONE, mode = 0u, an_t = 0u, an_g = 0u;
    uint name_seg = nth_seg(c, ch, end, nseg - 1u);
    uint name = (name_seg == NONE) ? NONE : c.payload[name_seg];
    uint tdef = NONE;
    bool uqself = qself && c.payload[node] == 0u;
    if (uqself) {
        // Unqualified `<Q>::Assoc` (e.g. `<Self>::Unsigned` from macro `$float:ty` expansion): unwrap any `TY_PAREN`
        // layers around `Q` and dispatch through the same shorthand rules as `Self::Assoc` / `T::Assoc`.
        uint qinner = qnode;
        for (uint up = 0u; up < 8u && qinner != NONE && kind_of(c.head[qinner]) == K_TY_PAREN; up++) {  // fuel: bounded (up < 8)
            uint c2 = qinner + 1u, e2 = qinner + c.size[qinner], next = NONE;
            for (uint f2 = 0u; c2 < e2 && next == NONE; c2 += c.size[c2]) {
                FUEL_STEP(c.nt.fu, f2, KIDS_TY);
                if (is_ty_kind(kind_of(c.head[c2]))) next = c2;
            }
            qinner = next;
        }
        if (qinner != NONE && kind_of(c.head[qinner]) == K_TY_PATH && (flags_of(c.head[qinner]) & A_F_QSELF) == 0u) {
            uint qp = c.ppos[qinner];
            if (qp != NONE && (c.pflags[qp] & PF_REST_MASK) == 0u) {
                res = c.pres[qp];
                cls = res_class(res);
                pay = res_payload(res);
            }
        }
    }
    if (qself && !uqself) {
        if (qkid == NONE) { info.z = 3u; return info; }
        uint ntrait = c.payload[node];
        uint tseg = nth_seg(c, ch, end, ntrait == 0u ? 0u : ntrait - 1u);
        if (cls != RC_DEF || tseg == NONE) { info.z = 5u; return info; }
        push_kid(k, w, qkid);
        an_t = push_seg_args(c, k, w, tseg);
        uint4 di = c.nt.d0[pay];
        uint dk = di.y & 0xFFu;
        if (dk == DK_ASSOC_TY && rest == 0u) {
            item = pay;
            tdef = c.nt.d0[pay].w;
            mode = 1u;
        } else if (dk == DK_TRAIT && rest == 1u) {
            tdef = pay;
            mode = 2u;
        } else {
            info.z = 5u;
            return info;
        }
        uint tn = c.nt.d0[tdef].x;
        if (!push_defaults(c, k, w, tn, c.ginfo[tn].x - 1u, an_t)) { info.z = 1u; return info; }
        if (mode == 2u) {
            item = find_assoc(c.head, c.size, c.ppos, c.pres, c.pflags, c.nt, tdef, name, hops, nh);
            if (item == NONE) { info.z = 6u; return info; }
            for (uint i = 0u; i < nh; i++) push_kid(k, w, kid_w(c, hops[i]));  // fuel: bounded (nh <= 3)
        }
    } else {
        if (rest != 1u || (!uqself && nseg < 2u) || (uqself && nseg != 1u)) { info.z = 5u; return info; }
        if (cls == RC_DEF && (c.nt.d0[pay].y & 0xFFu) == DK_TY_PARAM) {
            uint bnode = find_param_bound(c.head, c.parent, c.size, c.ppos, c.pres, c.pflags, c.nt, node,
                                          RC_DEF, c.nt.d0[pay].x, name, hops, nh, item);
            uint bw = kid_w(c, bnode);
            if (bnode == NONE || bw == NONE) { info.z = 6u; return info; }
            mode = 3u;
            push_kid(k, w, bw);
        } else if (cls == RC_SELF_TY_PARAM) {
            item = find_assoc(c.head, c.size, c.ppos, c.pres, c.pflags, c.nt, pay, name, hops, nh);
            if (item != NONE) {
                mode = 4u;
                tdef = pay;
            } else {
                uint bnode = find_param_bound(c.head, c.parent, c.size, c.ppos, c.pres, c.pflags, c.nt, node,
                                              RC_SELF_TY_PARAM, NONE, name, hops, nh, item);
                uint bw = kid_w(c, bnode);
                if (bnode == NONE || bw == NONE) { info.z = 6u; return info; }
                mode = 3u;
                push_kid(k, w, bw);
            }
        } else if (cls == RC_SELF_TY_ALIAS && (c.nt.d0[pay].y & 0xFFu) == DK_IMPL) {
            uint impl_ = c.nt.d0[pay].x;
            if ((flags_of(c.head[impl_]) & A_F_TRAIT) != 0u) {
                uint tp = impl_ + 1u, iend = impl_ + c.size[impl_], f = 0u;
                while (tp < iend && !is_ty_kind(kind_of(c.head[tp]))) {
                    FUEL_STEP(c.nt.fu, f, IMPL_TRAIT);
                    tp += c.size[tp];
                }
                uint td = (tp < iend) ? bound_trait(c.ppos, c.pres, c.pflags, c.nt, tp) : NONE;
                uint kw = (tp < iend) ? kid_w(c, tp) : NONE;
                if (td != NONE && kw != NONE) {
                    item = find_assoc(c.head, c.size, c.ppos, c.pres, c.pflags, c.nt, td, name, hops, nh);
                    if (item != NONE) {
                        mode = 5u;
                        push_kid(k, w, kw);
                    }
                }
            }
            if (item == NONE) {
                uint bnode = find_param_bound(c.head, c.parent, c.size, c.ppos, c.pres, c.pflags, c.nt, node,
                                              RC_SELF_TY_ALIAS, pay, name, hops, nh, item);
                uint bw = kid_w(c, bnode);
                if (bnode == NONE || bw == NONE) { info.z = 6u; return info; }
                mode = 3u;
                push_kid(k, w, bw);
            }
        } else {
            info.z = 5u;
            return info;
        }
        if (mode == 3u) { /* hops were found together with the bound */ }
        for (uint i = 0u; i < nh; i++) push_kid(k, w, kid_w(c, hops[i]));  // fuel: bounded (nh <= 3)
    }
    if (name_seg != NONE) an_g = push_seg_args(c, k, w, name_seg);
    info.x = an_t | (nh << 8) | (an_g << 16) | (mode << 28);
    info.y = item;
    info.w = tdef;
    return info;
}

// Enumerates the kids of W node `w` (arena node `node`, op `op`). Returns info (see the header comment).
TY_INLINE uint4 enum_kids(thread const KidCtx& c, uint w, uint node, uint op, thread Kids& k) {
    uint4 info = uint4(0u, 0u, 0u, 0u);
    uint h = c.head[node];
    uint end = node + c.size[node];
    switch (op) {
        case OP_PAREN: case OP_REF: case OP_PTR: case OP_SLICE: case OP_TUPLE: case OP_FN_PTR: {
            uint ch = node + 1u, f = 0u;
            while (ch < end) {
                FUEL_STEP(c.nt.fu, f, KIDS_TY);
                uint kw = kid_w(c, ch);
                if (kw != NONE && is_ty_kind(kind_of(c.head[ch]))) push_kid(k, w, kw);
                ch += c.size[ch];
            }
            break;
        }
        case OP_PAREN_SEG: {
            // `Fn(A, B) -> R`: the inputs form a tuple; the return type is not an input.
            uint last = ((h >> 16) & A_F_HAS_RET) != 0u ? last_child(c.head, c.size, node, c.nt.fu) : NONE;
            uint ch = node + 1u, f = 0u;
            while (ch < end) {
                FUEL_STEP(c.nt.fu, f, KIDS_PAREN_SEG);
                uint kw = kid_w(c, ch);
                if (ch != last && kw != NONE && is_ty_kind(kind_of(c.head[ch]))) push_kid(k, w, kw);
                ch += c.size[ch];
            }
            break;
        }
        case OP_ARRAY: {
            uint ch = node + 1u, f = 0u;
            while (ch < end) {
                FUEL_STEP(c.nt.fu, f, KIDS_ARRAY);
                uint ck = kind_of(c.head[ch]);
                uint kw = kid_w(c, ch);
                if (kw != NONE && (is_ty_kind(ck) || ck == K_ARRAY_LEN)) push_kid(k, w, kw);
                ch += c.size[ch];
            }
            break;
        }
        case OP_PATH:
            info = path_kids(c, w, node, k);
            break;
        case OP_DYN: {
            // kids = the bounds, then one term per assoc type binding; `aux` says what each is: kind << 28 with 1 = a
            // bound (bit 27 = auto trait, low bits = trait def), 2 = a binding (low bits = assoc item def), 3 = a
            // binding to `()` (`Fn()` without a return type; the kid is only a placeholder).
            uint ch = node + 1u, f = 0u;
            while (ch < end) {
                FUEL_STEP(c.nt.fu, f, DYN_BOUNDS);
                if (kind_of(c.head[ch]) == K_TRAIT_BOUND) {
                    uint td = bound_trait(c.ppos, c.pres, c.pflags, c.nt, ch);
                    uint kw = kid_w(c, ch);
                    if (td != NONE && kw != NONE) {
                        bool au = (flags_of(c.head[c.nt.d0[td].x]) & A_F_AUTO) != 0u;
                        push_kid_aux(k, w, kw, (1u << 28) | (au ? (1u << 27) : 0u) | td);
                    }
                }
                ch += c.size[ch];
            }
            ch = node + 1u;
            f = 0u;
            while (ch < end) {
                FUEL_STEP(c.nt.fu, f, DYN_BINDINGS);
                uint td = (kind_of(c.head[ch]) == K_TRAIT_BOUND) ? bound_trait(c.ppos, c.pres, c.pflags, c.nt, ch) : NONE;
                uint seg = (td == NONE) ? NONE : last_child(c.head, c.size, ch, c.nt.fu);
                if (seg != NONE && kind_of(c.head[seg]) == K_PATH_SEG) {
                    uint hops[3];
                    uint nh = 0u;
                    if ((flags_of(c.head[seg]) & A_F_PAREN_ARGS) != 0u) {
                        uint item = find_assoc(c.head, c.size, c.ppos, c.pres, c.pflags, c.nt, td, c.sym_output, hops, nh);
                        uint ret = ((flags_of(c.head[seg]) & A_F_HAS_RET) != 0u) ? last_child(c.head, c.size, seg, c.nt.fu) : NONE;
                        if (item != NONE) {
                            if (ret != NONE && kid_w(c, ret) != NONE) push_kid_aux(k, w, kid_w(c, ret), (2u << 28) | item);
                            else if (kid_w(c, seg) != NONE) push_kid_aux(k, w, kid_w(c, seg), (3u << 28) | item);
                        }
                    } else {
                        uint a = seg + 1u, aend = seg + c.size[seg], fa = 0u;
                        while (a < aend) {
                            FUEL_STEP(c.nt.fu, fa, DYN_ARGS);
                            if (kind_of(c.head[a]) == K_ASSOC_BINDING && (flags_of(c.head[a]) & A_F_ASSOC_BOUND) == 0u) {
                                uint item = find_assoc(c.head, c.size, c.ppos, c.pres, c.pflags, c.nt, td, c.payload[a], hops, nh);
                                uint x = a + 1u, xend = a + c.size[a], term = NONE, fx = 0u;
                                while (x < xend && term == NONE) {
                                    FUEL_STEP(c.nt.fu, fx, DYN_TERM);
                                    uint xk = kind_of(c.head[x]);
                                    if (is_ty_kind(xk) || xk == K_CONST_ARG) term = x;
                                    x += c.size[x];
                                }
                                if (item != NONE && kid_w(c, term) != NONE) push_kid_aux(k, w, kid_w(c, term), (2u << 28) | item);
                            }
                            a += c.size[a];
                        }
                    }
                }
                ch += c.size[ch];
            }
            break;
        }
        case OP_TRAITREF: case OP_BOUND: {
            // kids = [self (when it is a W node)] ++ explicit args ++ defaults; info = (start, explicit count, error, self code)
            uint p = c.ppos[node];
            uint tdef = (op == OP_BOUND) ? bound_trait(c.ppos, c.pres, c.pflags, c.nt, node)
                                         : ((p != NONE && res_class(c.pres[p]) == RC_DEF) ? res_payload(c.pres[p]) : NONE);
            if (tdef == NONE) { info.z = 3u; break; }
            uint par = c.parent[node];
            uint pk = (par == NONE) ? 0u : kind_of(c.head[par]);
            uint self_kid = NONE;
            if (op == OP_TRAITREF) {
                self_kid = kid_w(c, impl_self_node(c.head, c.size, par, c.nt.fu));
                info.w = 0u;
            } else if (pk == K_TYPE_PARAM) {
                info.w = 1u;
            } else if (pk == K_TRAIT) {
                info.w = 2u;
            } else if (pk == K_WHERE_TYPE) {
                uint x = par + 1u, xend = par + c.size[par], f = 0u;
                while (x < xend && !is_ty_kind(kind_of(c.head[x]))) {
                    FUEL_STEP(c.nt.fu, f, BOUND_SELF);
                    x += c.size[x];
                }
                self_kid = kid_w(c, x < xend ? x : NONE);
            } else if (pk == K_TYPE_ALIAS || pk == K_TY_IMPL) {
                self_kid = kid_w(c, par);
            } else {
                info.w = 4u;
            }
            if (info.w == 0u) {
                if (self_kid == NONE) { info.z = 3u; break; }
                push_kid(k, w, self_kid);
            }
            info.x = k.n;
            uint seg = last_child(c.head, c.size, node, c.nt.fu);
            if (seg == NONE || kind_of(c.head[seg]) != K_PATH_SEG) { info.z = 3u; break; }
            if ((flags_of(c.head[seg]) & A_F_PAREN_ARGS) != 0u) {
                uint kw = kid_w(c, seg);
                if (kw == NONE) { info.z = 3u; break; }
                push_kid(k, w, kw);
                info.y = 1u;
            } else {
                info.y = push_seg_args(c, k, w, seg);
            }
            uint tn = c.nt.d0[tdef].x;
            if (!push_defaults(c, k, w, tn, c.ginfo[tn].x - 1u, info.y)) info.z = 1u;
            break;
        }
        case OP_SELF_PARAM: {
            if ((flags_of(h) & A_F_TYPED) != 0u) {
                uint ch = node + 1u, f = 0u;
                while (ch < end) {
                    FUEL_STEP(c.nt.fu, f, SELF_TYPED);
                    uint kw = kid_w(c, ch);
                    if (kw != NONE && is_ty_kind(kind_of(c.head[ch]))) push_kid(k, w, kw);
                    ch += c.size[ch];
                }
            } else {
                // Plain `self`, `&self`, `&mut self`: Self is the trait's Self parameter, or the impl's self type.
                uint fn_ = c.parent[node];
                fn_ = (fn_ == NONE) ? NONE : c.parent[fn_];
                uint il = (fn_ == NONE) ? NONE : c.parent[fn_];
                uint own = (il == NONE) ? NONE : c.parent[il];
                if (own != NONE && kind_of(c.head[own]) == K_IMPL) {
                    uint kw = kid_w(c, impl_self_node(c.head, c.size, own, c.nt.fu));
                    if (kw == NONE) info.z = 1u; else push_kid(k, w, kw);
                } else {
                    info.y = 1u;  // trait context: `Self` is the preseeded type
                }
            }
            break;
        }
        case OP_SIG: {
            // PARAMS: one kid per parameter (its type, or the SELF_PARAM node), then the return type.
            uint ch = node + 1u, fp = 0u;
            while (ch < end) {
                FUEL_STEP(c.nt.fu, fp, SIG_PARAMS);
                uint ck = kind_of(c.head[ch]);
                if (ck == K_SELF_PARAM) {
                    uint kw = kid_w(c, ch);
                    if (kw != NONE) { push_kid(k, w, kw); info.x++; }
                } else if (ck == K_PARAM) {
                    if ((flags_of(c.head[ch]) & A_F_VARIADIC) == 0u) {
                        uint kw = kid_w(c, last_child(c.head, c.size, ch, c.nt.fu));
                        if (kw != NONE) { push_kid(k, w, kw); info.x++; } else { info.z = 1u; }
                    }
                }
                ch += c.size[ch];
            }
            uint f = c.parent[node];
            if (f != NONE && kind_of(c.head[f]) == K_FN && (flags_of(c.head[f]) & A_F_HAS_RET) != 0u) {
                // The return type follows PARAMS; a trailing WHERE or FN_BODY are not types.
                uint fend = f + c.size[f];
                uint rc = node + c.size[node];
                uint rt = NONE, fr = 0u;
                while (rc < fend) {
                    FUEL_STEP(c.nt.fu, fr, SIG_RET);
                    if (is_ty_kind(kind_of(c.head[rc]))) { rt = rc; break; }
                    rc += c.size[rc];
                }
                uint kw = kid_w(c, rt);
                if (kw != NONE) { push_kid(k, w, kw); info.y = 1u; } else { info.z = 1u; }
            }
            break;
        }
        default:
            break;
    }
    return info;
}

#define KID_BINDINGS \
    device const uint* head [[buffer(0)]], device const uint* parent [[buffer(1)]], \
    device const uint* size [[buffer(2)]], device const uint* payload [[buffer(3)]], \
    device const uint* wpos [[buffer(4)]], device const uint* ppos [[buffer(5)]], \
    device const uint* pres [[buffer(6)]], device const uint* pflags [[buffer(7)]], \
    device const uint4* ginfo [[buffer(8)]], device const ulong* ekey [[buffer(9)]], \
    device const uint* eval [[buffer(10)]], device const uint2* seg [[buffer(11)]], \
    device const uint4* d1 [[buffer(12)]], device const uint4* d0 [[buffer(13)]], \
    constant uint& sb [[buffer(14)]]

kernel void ty_kids_count(
    KID_BINDINGS,
    device uint4* wrec  [[buffer(15)]],
    device uint4* winfo [[buffer(16)]],
    device uint* kcount [[buffer(17)]],
    constant uint& n    [[buffer(18)]],
    constant uint& sym_output [[buffer(21)]],
    device atomic_uint* fu_buf [[buffer(30)]],
    uint w [[thread_position_in_grid]]
) {
    if (w >= n) return;
    TyFuel tf = ty_fuel_begin(fu_buf, TY_K_ty_kids_count, TY_CAP_ty_kids_count);
    thread TyFuel* fu = &tf;
    KidCtx c = {sym_output, head, parent, size, payload, wpos, ppos, pres, pflags, ginfo, {ekey, eval, seg, d1, d0, sb, fu}};
    uint4 r = wrec[w];
    Kids k = {nullptr, 0u, 0u, false, 0u, nullptr};
    uint4 info = enum_kids(c, w, r.x, r.w, k);
    winfo[w] = info;
    wrec[w].z = k.n;
    kcount[w] = k.n + (r.w == OP_PATH ? shorthand_pad(d0, ginfo, info, k.n) : 0u);
}

kernel void ty_kids_emit(
    KID_BINDINGS,
    device uint4* wrec       [[buffer(15)]],
    device const uint* koff  [[buffer(16)]],
    device uint* wkids       [[buffer(17)]],
    constant uint& kcap      [[buffer(19)]],
    device uint* wkaux       [[buffer(20)]],
    constant uint& sym_output [[buffer(21)]],
    constant uint& n         [[buffer(18)]],
    device atomic_uint* fu_buf [[buffer(30)]],
    uint w [[thread_position_in_grid]]
) {
    if (w >= n) return;
    uint4 r = wrec[w];
    uint k0 = koff[w];
    wrec[w].y = k0;
    if (r.z == 0u) return;
    TyFuel tf = ty_fuel_begin(fu_buf, TY_K_ty_kids_emit, TY_CAP_ty_kids_emit);
    thread TyFuel* fu = &tf;
    KidCtx c = {sym_output, head, parent, size, payload, wpos, ppos, pres, pflags, ginfo, {ekey, eval, seg, d1, d0, sb, fu}};
    Kids k = {wkids, k0, 0u, true, kcap, wkaux};
    enum_kids(c, w, r.x, r.w, k);
}
