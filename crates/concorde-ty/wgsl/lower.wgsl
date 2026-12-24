// Lowering round step kernel (port of shaders/lower.metal).

//=== h:lower
fn first_default(op: u32, info: vec4<u32>) -> u32 {
    if (op == OP_BOUND || op == OP_TRAITREF) {
        return info.x + info.y;
    }
    return info.x;
}

fn kid_node(w: u32, kid0: u32, i: u32, dfirst: u32) -> u32 {
    let t = w + ld_g_wkids(kid0 + i);
    let d = ld2_g_winst(w).y;
    if (d != NONE && i >= dfirst) {
        return t + d;
    }
    return t;
}

fn env_arg(u: u32, k: u32) -> u32 {
    var kk = k;
    let ru = ld4_g_wrec(u);
    let iu = ld4_g_winfo(u);
    if (ru.w == OP_BOUND || ru.w == OP_TRAITREF) {
        if (kk == 0u) {
            if (iu.w == 0u) {
                return ld_g_out(u + ld_g_wkids(ru.y));
            }
            if (iu.w == 1u) {
                return ld_g_pout(ld_g_parent(ru.x));
            }
            if (iu.w == 2u) {
                return TY_SELF_PARAM;
            }
            return TY_ERROR;
        }
        kk = iu.x + kk - 1u;
    }
    if (kk >= ru.z) {
        return TY_ERROR;
    }
    return ld_g_out(kid_node(u, ru.y, kk, first_default(ru.w, iu)));
}

fn find_const_param(node: u32, sym: u32, fu: ptr<function, TyFuel>) -> u32 {
    var owner = enclosing_owner(node, fu);
    var level = 0u;
    loop {
        if (!(level < 2u && owner != NONE)) {
            break;
        }
        let g = find_child(owner, K_GENERICS, fu);
        if (g != NONE) {
            var c = g + 1u;
            let end = g + ld_g_size(g);
            var f = 0u;
            loop {
                if (!(c < end)) {
                    break;
                }
                if (!fuel_step(fu, &f, FS_CONST_PARAM, FB_CONST_PARAM)) {
                    break;
                }
                if (kind_of(ld_g_head(c)) == K_CONST_PARAM && ld_g_payload(c) == sym) {
                    return c;
                }
                c = c + ld_g_size(c);
            }
        }
        owner = parent_owner(owner);
        level = level + 1u;
    }
    return NONE;
}

fn set_out(slot: u32, v: u32) {
    st4_g_treq(slot, vec4<u32>(0u, v, 0u, 0u));
    st_g_tmode(slot, 6u);
}

fn req_type(slot: u32, kind: u32, a: u32, b: u32, flags: u32) {
    st4_g_treq(slot, vec4<u32>(kind, a, b, flags));
    st_g_tmode(slot, 1u);
}

fn req_list(slot: u32, row_off: u32, n: u32, mode: u32) {
    st2_g_lreq(slot, vec2<u32>(row_off, n));
    st_g_tmode(slot, mode);
}

//=== ty_step_a
@group(0) @binding(0) var<storage, read> g_head: array<u32>;
@group(0) @binding(1) var<storage, read> g_parent: array<u32>;
@group(0) @binding(2) var<storage, read> g_size: array<u32>;
@group(0) @binding(3) var<storage, read> g_payload: array<u32>;
@group(0) @binding(4) var<storage, read> g_wrec: array<u32>;  // vec4
@group(0) @binding(5) var<storage, read> g_winfo: array<u32>;  // vec4
@group(0) @binding(6) var<storage, read> g_wkids: array<u32>;
@group(0) @binding(7) var<storage, read> g_wleaf: array<u32>;  // vec4
@group(0) @binding(8) var<storage, read_write> g_out: array<u32>;
@group(0) @binding(9) var<storage, read_write> g_treq: array<u32>;  // vec4
@group(0) @binding(10) var<storage, read_write> g_lreq: array<u32>;  // vec2
@group(0) @binding(11) var<storage, read_write> g_lsc: array<u32>;
@group(0) @binding(12) var<storage, read_write> g_tmode: array<u32>;
@group(0) @binding(13) var<storage, read> g_ents: array<u32>;  // vec4
@group(0) @binding(14) var<storage, read> g_pool: array<u32>;
@group(0) @binding(15) var<storage, read> g_ppos: array<u32>;
@group(0) @binding(16) var<storage, read> g_pres: array<u32>;
@group(0) @binding(17) var<storage, read> g_pflags: array<u32>;
@group(0) @binding(18) var<storage, read> g_d0: array<u32>;  // vec4
@group(0) @binding(19) var<storage, read> g_ginfo: array<u32>;  // vec4
@group(0) @binding(20) var<storage, read> g_pout: array<u32>;
@group(0) @binding(21) var<storage, read> g_gident: array<u32>;
@group(0) @binding(22) var<storage, read> g_dof: array<u32>;
@group(0) @binding(23) var<storage, read_write> g_status: array<atomic<u32>>;
@group(0) @binding(24) var<storage, read> g_n: array<u32>;
@group(0) @binding(25) var<storage, read> g_active: array<u32>;
@group(0) @binding(26) var<storage, read> g_pidx: array<u32>;
@group(0) @binding(27) var<storage, read> g_wenv: array<u32>;
@group(0) @binding(28) var<storage, read> g_winst: array<u32>;  // vec2
@group(0) @binding(29) var<storage, read> g_wkaux: array<u32>;
@group(0) @binding(30) var<storage, read_write> g_fu: array<atomic<u32>>;

@compute @workgroup_size(256)
fn ty_step_a(@builtin(global_invocation_id) gid: vec3<u32>) {
    let slot = gid.x;
    if (slot >= ld_g_n(0)) {
        return;
    }
    st_g_tmode(slot, 0u);
    st4_g_treq(slot, vec4<u32>(0u, 0u, 0u, 0u));
    st2_g_lreq(slot, vec2<u32>(0u, NO_REQ));
    let w = ld_g_active(slot);
    if (ld_g_out(w) != UNSET) {
        return;
    }
    var fu = ty_fuel_begin(TY_K_ty_step_a, TY_CAP_ty_step_a);
    let r = ld4_g_wrec(w);
    let node = r.x;
    let kid0 = r.y;
    let nk = r.z;
    let op = r.w;
    let info = ld4_g_winfo(w);
    let dfirst = first_default(op, info);
    var kf = 0u;
    var i = 0u;
    var f = 0u;
    loop {
        if (!(i < nk)) {
            break;
        }
        if (!fuel_step(&fu, &f, FS_READY, FB_READY)) {
            break;
        }
        let o = ld_g_out(kid_node(w, kid0, i, dfirst));
        if (o == UNSET) {
            return;
        }
        kf = kf | elem_flags(o);
        i = i + 1u;
    }
    let row_off = kid0 + ROW_SLACK * w;
    let h = ld_g_head(node);
    let fl = flags_of(h);

    if (op == OP_NEVER) {
        set_out(slot, TY_NEVER);
        return;
    }
    if (op == OP_INFER) {
        set_out(slot, TY_ERROR);
        return;
    }
    if (op == OP_UNSUPPORTED) {
        let k = kind_of(h);
        var reason = ERR_MACRO;
        if (k == K_TY_DYN) {
            reason = ERR_DYN;
        } else if (k == K_TY_IMPL) {
            reason = ERR_IMPL_TRAIT;
        }
        set_out(slot, TY_ERR0 + reason);
        return;
    }
    if (op == OP_ASSOC_SELF) {
        req_type(slot, TK_ALIAS_PROJ, ld_g_dof(node), ld_g_gident(node), TF_HAS_PARAM | TF_HAS_PROJ);
        return;
    }
    if (op == OP_DYN) {
        var principal = NONE;
        var plist = 0u;
        var na = 0u;
        var nb = 0u;
        var autos: array<u32, 8>;
        var bi: array<u32, 8>;
        var bt: array<u32, 8>;
        var bad = false;
        var i = 0u;
        var f = 0u;
        loop {
            if (!(i < nk)) {
                break;
            }
            if (!fuel_step(&fu, &f, FS_DYN_KIDS, FB_DYN_KIDS)) {
                break;
            }
            let ax = ld_g_wkaux(kid0 + i);
            let kd = ax >> 28u;
            let pl = ax & 0x07FFFFFFu;
            let o = ld_g_out(w + ld_g_wkids(kid0 + i));
            if (kd == 1u) {
                if (((ax >> 27u) & 1u) != 0u) {
                    if (na < 8u) {
                        autos[na] = pl;
                        na = na + 1u;
                    } else {
                        bad = true;
                    }
                } else if (principal == NONE) {
                    principal = pl;
                    plist = o;
                }
            } else if (kd == 2u || kd == 3u) {
                if (nb < 8u) {
                    bi[nb] = pl;
                    if (kd == 3u) {
                        bt[nb] = TY_UNIT;
                    } else {
                        bt[nb] = o;
                    }
                    nb = nb + 1u;
                } else {
                    bad = true;
                }
            }
            i = i + 1u;
        }
        var si = 1u;
        loop {
            if (!(si < na)) {
                break;
            }
            let v = autos[si];
            var j = si;
            loop {
                if (!(j > 0u && autos[j - 1u] > v)) {
                    break;
                }
                autos[j] = autos[j - 1u];
                j = j - 1u;
            }
            autos[j] = v;
            si = si + 1u;
        }
        si = 1u;
        loop {
            if (!(si < nb)) {
                break;
            }
            let vi = bi[si];
            let vt = bt[si];
            var j = si;
            loop {
                if (!(j > 0u && (bi[j - 1u] > vi || (bi[j - 1u] == vi && bt[j - 1u] > vt)))) {
                    break;
                }
                bi[j] = bi[j - 1u];
                bt[j] = bt[j - 1u];
                j = j - 1u;
            }
            bi[j] = vi;
            bt[j] = vt;
            si = si + 1u;
        }
        var nargs = 0u;
        if (principal != NONE && plist != 0u && plist != UNSET) {
            let ln = ld_g_pool(plist - 1u);
            if (ln > 0u) {
                nargs = ln - 1u;
            }
        }
        let total = 4u + na + nargs + 2u * nb;
        if (bad || total > nk + ROW_SLACK) {
            set_out(slot, TY_ERR0 + ERR_DYN);
            return;
        }
        var q = 0u;
        var af = 0u;
        st_g_lsc(row_off + q, principal);
        q = q + 1u;
        st_g_lsc(row_off + q, na);
        q = q + 1u;
        var ai = 0u;
        loop {
            if (!(ai < na)) {
                break;
            }
            st_g_lsc(row_off + q, autos[ai]);
            q = q + 1u;
            ai = ai + 1u;
        }
        st_g_lsc(row_off + q, nargs);
        q = q + 1u;
        i = 0u;
        f = 0u;
        loop {
            if (!(i < nargs)) {
                break;
            }
            if (!fuel_step(&fu, &f, FS_DYN_PRINCIPAL_ARGS, FB_DYN_PRINCIPAL_ARGS)) {
                break;
            }
            let v = ld_g_pool(plist + 1u + i);
            st_g_lsc(row_off + q, v);
            q = q + 1u;
            af = af | elem_flags(v);
            i = i + 1u;
        }
        st_g_lsc(row_off + q, nb);
        q = q + 1u;
        i = 0u;
        loop {
            if (!(i < nb)) {
                break;
            }
            st_g_lsc(row_off + q, bi[i]);
            q = q + 1u;
            st_g_lsc(row_off + q, bt[i]);
            q = q + 1u;
            af = af | elem_flags(bt[i]);
            i = i + 1u;
        }
        st4_g_treq(slot, vec4<u32>(TK_DYN, 0u, ld4_g_wleaf(w).w, af));
        req_list(slot, row_off, total, 2u);
        return;
    }
    if (op == OP_PAREN) {
        set_out(slot, ld_g_out(w + ld_g_wkids(kid0)));
        return;
    }
    if (op == OP_REF) {
        var tk = TK_REF;
        if ((fl & A_F_PTR_MUT) != 0u) {
            tk = TK_REF_MUT;
        }
        req_type(slot, tk, ld_g_out(w + ld_g_wkids(kid0)), 0u, kf);
        return;
    }
    if (op == OP_PTR) {
        var tk = TK_PTR_CONST;
        if ((fl & A_F_PTR_MUT) != 0u) {
            tk = TK_PTR_MUT;
        }
        req_type(slot, tk, ld_g_out(w + ld_g_wkids(kid0)), 0u, kf);
        return;
    }
    if (op == OP_SLICE) {
        req_type(slot, TK_SLICE, ld_g_out(w + ld_g_wkids(kid0)), 0u, kf);
        return;
    }
    if (op == OP_TUPLE || op == OP_PAREN_SEG) {
        if (nk == 0u) {
            set_out(slot, TY_UNIT);
            return;
        }
        var i = 0u;
        var f = 0u;
        loop {
            if (!(i < nk)) {
                break;
            }
            if (!fuel_step(&fu, &f, FS_TUPLE, FB_TUPLE)) {
                break;
            }
            st_g_lsc(row_off + i, ld_g_out(w + ld_g_wkids(kid0 + i)));
            i = i + 1u;
        }
        st4_g_treq(slot, vec4<u32>(TK_TUPLE, 0u, 0u, kf));
        req_list(slot, row_off, nk, 2u);
        return;
    }
    if (op == OP_ARRAY) {
        if (nk != 2u) {
            set_out(slot, TY_ERROR);
            return;
        }
        let elem = ld_g_out(w + ld_g_wkids(kid0));
        let len = ld_g_out(w + ld_g_wkids(kid0 + 1u));
        req_type(slot, TK_ARRAY, elem, len & ~CONST_TAG, kf);
        return;
    }
    if (op == OP_FN_PTR || op == OP_SIG) {
        let sig = op == OP_SIG;
        var n_in = info.x;
        if (!sig) {
            var adj = 0u;
            if ((fl & A_F_HAS_RET) != 0u && nk > 0u) {
                adj = 1u;
            }
            n_in = nk - adj;
        }
        var has_ret = false;
        if (sig) {
            has_ret = info.y != 0u;
        } else {
            has_ret = (fl & A_F_HAS_RET) != 0u && nk > 0u;
        }
        let leaf = ld4_g_wleaf(w);
        st_g_lsc(row_off, leaf.x);
        var i = 0u;
        var f = 0u;
        loop {
            if (!(i < n_in)) {
                break;
            }
            if (!fuel_step(&fu, &f, FS_FN_INPUTS, FB_FN_INPUTS)) {
                break;
            }
            st_g_lsc(row_off + 1u + i, ld_g_out(w + ld_g_wkids(kid0 + i)));
            i = i + 1u;
        }
        var retv = TY_UNIT;
        if (has_ret) {
            retv = ld_g_out(w + ld_g_wkids(kid0 + n_in));
        }
        st_g_lsc(row_off + 1u + n_in, retv);
        if (sig && leaf.y != 0u) {
            st_g_lsc(row_off + 1u + n_in, TY_ERR0 + ERR_ASYNC);
        }
        var tflags = kf;
        if (leaf.y != 0u && sig) {
            tflags = tflags | (TF_HAS_ERROR | TF_HAS_UNSUPPORTED);
        }
        st4_g_treq(slot, vec4<u32>(TK_FN_PTR, 0u, leaf.w, tflags));
        req_list(slot, row_off, n_in + 2u, 2u);
        return;
    }
    if (op == OP_SELF_PARAM) {
        if ((fl & A_F_TYPED) != 0u) {
            set_out(slot, ld_g_out(w + ld_g_wkids(kid0)));
            return;
        }
        var self_ty = TY_SELF_PARAM;
        if (info.y != 1u) {
            self_ty = ld_g_out(w + ld_g_wkids(kid0));
        }
        if ((fl & A_F_REF) != 0u) {
            var tk = TK_REF;
            if ((fl & A_F_SELF_MUT) != 0u) {
                tk = TK_REF_MUT;
            }
            req_type(slot, tk, self_ty, 0u, elem_flags(self_ty));
        } else {
            set_out(slot, self_ty);
        }
        return;
    }
    if (op == OP_ARRAY_LEN || op == OP_CONST_ARG) {
        let leaf = ld4_g_wleaf(w);
        if (leaf.x == 1u) {
            st_g_lsc(row_off, CK_VALUE);
            st_g_lsc(row_off + 1u, TY_UINT0 + 5u);
            st_g_lsc(row_off + 2u, leaf.y);
            st_g_lsc(row_off + 3u, leaf.z);
            req_list(slot, row_off, 4u, 4u);
            return;
        }
        if (leaf.x == 4u) {
            st_g_lsc(row_off, CK_VALUE);
            st_g_lsc(row_off + 1u, TY_BOOL);
            st_g_lsc(row_off + 2u, leaf.y);
            st_g_lsc(row_off + 3u, 0u);
            req_list(slot, row_off, 4u, 4u);
            return;
        }
        if (leaf.x == 5u) {
            st_g_lsc(row_off, CK_VALUE);
            st_g_lsc(row_off + 1u, TY_UINT0 + 4u);
            st_g_lsc(row_off + 2u, leaf.y);
            st_g_lsc(row_off + 3u, leaf.z);
            st_g_lsc(row_off + 4u, leaf.z);
            st_g_lsc(row_off + 5u, leaf.w);
            req_list(slot, row_off, 6u, 4u);
            return;
        }
        var pn = NONE;
        if (leaf.x == 2u) {
            pn = find_const_param(node, leaf.y, &fu);
        }
        var c = UNSET;
        if (pn != NONE) {
            let e = ld_g_wenv(w);
            if (e == 0u) {
                c = ld_g_pout(pn);
            } else {
                c = env_arg(e - 1u, ld_g_pidx(pn));
            }
            if (c == UNSET) {
                return;
            }
        }
        if (pn != NONE) {
            set_out(slot, c);
        } else {
            st_g_lsc(row_off, CK_ERROR);
            st_g_lsc(row_off + 1u, ERR_CONST_EXPR);
            st_g_lsc(row_off + 2u, 0u);
            st_g_lsc(row_off + 3u, 0u);
            req_list(slot, row_off, 4u, 4u);
        }
        return;
    }
    if (op == OP_TRAITREF || op == OP_BOUND) {
        if (info.z != 0u) {
            set_out(slot, 0u);
            return;
        }
        var self_ty = TY_ERROR;
        let first = info.x;
        if (info.w == 0u) {
            self_ty = ld_g_out(w + ld_g_wkids(kid0));
        } else if (info.w == 1u) {
            self_ty = ld_g_pout(ld_g_parent(node));
        } else if (info.w == 2u) {
            self_ty = TY_SELF_PARAM;
        }
        let total = 1u + (nk - first);
        let copies = ld2_g_winst(w).y != NONE;
        st_g_lsc(row_off, self_ty);
        var i = first;
        var f = 0u;
        loop {
            if (!(i < nk)) {
                break;
            }
            if (!fuel_step(&fu, &f, FS_TRAIT_ARGS, FB_TRAIT_ARGS)) {
                break;
            }
            var v = ld_g_out(kid_node(w, kid0, i, dfirst));
            if (!copies && i >= dfirst && v == TY_SELF_PARAM) {
                v = self_ty;
            } else if (!copies && i >= dfirst && (elem_flags(v) & TF_HAS_PARAM) != 0u) {
                v = TY_ERR0 + ERR_DEFAULT_PARAMS;
            }
            st_g_lsc(row_off + 1u + i - first, v);
            i = i + 1u;
        }
        req_list(slot, row_off, total, 5u);
        return;
    }
    if (op == OP_PATH) {
        let p = ld_g_ppos(node);
        var res = 0u;
        if (p != NONE) {
            res = ld_g_pres(p);
        }
        var pf = 0u;
        if (p != NONE) {
            pf = ld_g_pflags(p);
        }
        let rest = pf & PF_REST_MASK;
        let mode = info.x >> 28u;
        if (mode == 0u) {
            var bad = false;
            if (res == 0u) {
                bad = true;
            } else if (res_class(res) == RC_ERR) {
                bad = true;
            } else if ((pf & PF_UNRESOLVED) != 0u) {
                bad = true;
            }
            if (bad) {
                set_out(slot, TY_ERROR);
                return;
            }
        }
        let cls = res_class(res);
        let pay = res_payload(res);
        if (info.z == 8u) {
            let nargs = info.y;
            var nb = 0u;
            var af = 0u;
            var bi: array<u32, 8>;
            var bt: array<u32, 8>;
            var bad = nargs > nk;
            var i = nargs;
            var f = 0u;
            loop {
                if (!(i < nk && !bad)) {
                    break;
                }
                if (!fuel_step(&fu, &f, FS_DYN_KIDS, FB_DYN_KIDS)) {
                    break;
                }
                let ax = ld_g_wkaux(kid0 + i);
                let kd = ax >> 28u;
                if (kd != 2u && kd != 3u) {
                    i = i + 1u;
                    continue;
                }
                if (nb == 8u) {
                    bad = true;
                    break;
                }
                bi[nb] = ax & 0x07FFFFFFu;
                if (kd == 3u) {
                    bt[nb] = TY_UNIT;
                } else {
                    bt[nb] = ld_g_out(w + ld_g_wkids(kid0 + i));
                }
                nb = nb + 1u;
                i = i + 1u;
            }
            var si = 1u;
            loop {
                if (!(si < nb)) {
                    break;
                }
                let vi = bi[si];
                let vt = bt[si];
                var j = si;
                loop {
                    if (!(j > 0u && (bi[j - 1u] > vi || (bi[j - 1u] == vi && bt[j - 1u] > vt)))) {
                        break;
                    }
                    bi[j] = bi[j - 1u];
                    bt[j] = bt[j - 1u];
                    j = j - 1u;
                }
                bi[j] = vi;
                bt[j] = vt;
                si = si + 1u;
            }
            let total = 4u + nargs + 2u * nb;
            if (bad || total + 1u > nk + ROW_SLACK) {
                set_out(slot, TY_ERR0 + ERR_DYN);
                return;
            }
            let au = (flags_of(ld_g_head(ld4_g_d0(pay).x)) & A_F_AUTO) != 0u;
            var q = 0u;
            if (au) {
                st_g_lsc(row_off + q, NONE);
            } else {
                st_g_lsc(row_off + q, pay);
            }
            q = q + 1u;
            if (au) {
                st_g_lsc(row_off + q, 1u);
            } else {
                st_g_lsc(row_off + q, 0u);
            }
            q = q + 1u;
            var total_ = total;
            if (au) {
                st_g_lsc(row_off + q, pay);
                q = q + 1u;
                total_ = total_ + 1u;
            }
            st_g_lsc(row_off + q, nargs);
            q = q + 1u;
            i = 0u;
            f = 0u;
            loop {
                if (!(i < nargs)) {
                    break;
                }
                if (!fuel_step(&fu, &f, FS_DYN_PRINCIPAL_ARGS, FB_DYN_PRINCIPAL_ARGS)) {
                    break;
                }
                let v = ld_g_out(w + ld_g_wkids(kid0 + i));
                st_g_lsc(row_off + q, v);
                q = q + 1u;
                af = af | elem_flags(v);
                i = i + 1u;
            }
            st_g_lsc(row_off + q, nb);
            q = q + 1u;
            i = 0u;
            loop {
                if (!(i < nb)) {
                    break;
                }
                st_g_lsc(row_off + q, bi[i]);
                q = q + 1u;
                st_g_lsc(row_off + q, bt[i]);
                q = q + 1u;
                af = af | elem_flags(bt[i]);
                i = i + 1u;
            }
            st4_g_treq(slot, vec4<u32>(TK_DYN, 0u, ld4_g_wleaf(w).w, af));
            req_list(slot, row_off, total_, 2u);
            return;
        }
        if (info.z == 7u) {
            let ir = ld2_g_winst(w).x;
            if (ir == NONE) {
                set_out(slot, TY_ERR0 + ERR_ALIAS_PARAMS);
                return;
            }
            let o = ld_g_out(ir);
            if (o == UNSET) {
                return;
            }
            set_out(slot, o);
            return;
        }
        if (info.z != 0u) {
            var code = TY_ERROR;
            if (info.z >= 5u) {
                code = TY_ERR0 + ERR_ASSOC_SHORTHAND;
            }
            set_out(slot, code);
            return;
        }
        if (mode != 0u) {
            let an_t = info.x & 0xFFu;
            let nh = (info.x >> 8u) & 0xFFu;
            let an_g = (info.x >> 16u) & 0xFFFu;
            var n0 = 0u;
            var kp = 0u;
            var qself = 0u;
            var list = 0u;
            if (mode == 1u || mode == 2u) {
                let own_t = ld4_g_ginfo(ld4_g_d0(info.w).x).x;
                qself = ld_g_out(w + ld_g_wkids(kid0));
                n0 = own_t;
                kp = own_t;
            } else {
                if (mode == 4u) {
                    list = ld_g_gident(ld4_g_d0(info.w).x);
                } else {
                    list = ld_g_out(w + ld_g_wkids(kid0));
                    kp = 1u;
                }
                if (list == 0u || list == UNSET) {
                    set_out(slot, TY_ERR0 + ERR_ASSOC_SHORTHAND);
                    return;
                }
                n0 = ld_g_pool(list - 1u);
            }
            let e = ld_g_wenv(w);
            var u = NONE;
            var nu = 0u;
            if (e != 0u && mode >= 3u) {
                u = e - 1u;
                nu = ld4_g_wrec(u).z;
                let wu = ld4_g_wrec(u).w;
                if (wu == OP_BOUND || wu == OP_TRAITREF) {
                    nu = 1u + nu - ld4_g_winfo(u).x;
                }
                var waiting = false;
                var i = 0u;
                var f = 0u;
                loop {
                    if (!(i < nu)) {
                        break;
                    }
                    if (!fuel_step(&fu, &f, FS_PROJ_ENV, FB_PROJ_ENV)) {
                        break;
                    }
                    if (env_arg(u, i) == UNSET) {
                        waiting = true;
                        break;
                    }
                    i = i + 1u;
                }
                if (waiting) {
                    return;
                }
            }
            var bad = false;
            var nfin = n0;
            let hk = kid0 + kp;
            var hop = 0u;
            var fh = 0u;
            loop {
                if (!(hop < nh)) {
                    break;
                }
                if (!fuel_step(&fu, &fh, FS_PROJ_HOPS, FB_PROJ_HOPS)) {
                    break;
                }
                let hl = ld_g_out(w + ld_g_wkids(hk + hop));
                if (hl == 0u || hl == UNSET) {
                    bad = true;
                    break;
                }
                nfin = ld_g_pool(hl - 1u);
                hop = hop + 1u;
            }
            kp = kp + nh;
            let total = nfin + an_g;
            var too = bad;
            if (!too) {
                if (total > nk + ROW_SLACK + shorthand_pad(info, nk)) {
                    too = true;
                }
            }
            if (too) {
                aor_g_status(0u, 2u);
                set_out(slot, TY_ERR0 + ERR_ASSOC_SHORTHAND);
                return;
            }
            var af = 0u;
            var i = 0u;
            var f = 0u;
            loop {
                if (!(i < nfin)) {
                    break;
                }
                if (!fuel_step(&fu, &f, FS_PROJ_ARGS, FB_PROJ_ARGS)) {
                    break;
                }
                var idx = i;
                var v = NONE;
                var hh = nh;
                var fb = 0u;
                loop {
                    if (!(hh > 0u)) {
                        break;
                    }
                    if (!fuel_step(&fu, &fb, FS_PROJ_BACK, FB_PROJ_BACK)) {
                        break;
                    }
                    if (idx == 0u) {
                        hh = hh - 1u;
                        continue;
                    }
                    var nb = n0;
                    if (hh != 1u) {
                        nb = ld_g_pool(ld_g_out(w + ld_g_wkids(hk + hh - 2u)) - 1u);
                    }
                    let a = ld_g_pool(ld_g_out(w + ld_g_wkids(hk + hh - 1u)) + idx);
                    let k = hop_param(a);
                    if (k == NONE) {
                        v = hop_other(a);
                        break;
                    }
                    if (k >= nb) {
                        v = TY_ERROR;
                        break;
                    }
                    idx = k;
                    hh = hh - 1u;
                }
                if (v == NONE) {
                    if (mode == 1u || mode == 2u) {
                        if (idx == 0u) {
                            v = qself;
                        } else {
                            v = ld_g_out(w + ld_g_wkids(kid0 + idx));
                        }
                        if (idx > an_t && v == TY_SELF_PARAM) {
                            v = qself;
                        }
                    } else {
                        v = ld_g_pool(list + idx);
                        if (u != NONE) {
                            let k = hop_param(v);
                            if (k == NONE) {
                                v = hop_other(v);
                            } else if (k < nu) {
                                v = env_arg(u, k);
                            } else {
                                v = TY_ERROR;
                            }
                        }
                    }
                }
                st_g_lsc(row_off + i, v);
                af = af | elem_flags(v);
                i = i + 1u;
            }
            i = 0u;
            f = 0u;
            loop {
                if (!(i < an_g)) {
                    break;
                }
                if (!fuel_step(&fu, &f, FS_PROJ_OWN_ARGS, FB_PROJ_OWN_ARGS)) {
                    break;
                }
                let v = ld_g_out(w + ld_g_wkids(kid0 + kp + i));
                st_g_lsc(row_off + nfin + i, v);
                af = af | elem_flags(v);
                i = i + 1u;
            }
            st4_g_treq(slot, vec4<u32>(TK_ALIAS_PROJ, info.y, 0u, af | TF_HAS_PROJ));
            req_list(slot, row_off, total, 3u);
            return;
        }
        if (rest != 0u || (fl & A_F_QSELF) != 0u) {
            set_out(slot, TY_ERR0 + ERR_ASSOC_SHORTHAND);
            return;
        }
        if (cls == RC_PRIM) {
            set_out(slot, prim_ty(pay));
            return;
        }
        if (cls == RC_SELF_TY_PARAM) {
            let e = ld_g_wenv(w);
            var so = TY_SELF_PARAM;
            if (e != 0u) {
                let wu = ld4_g_wrec(e - 1u).w;
                if (wu == OP_BOUND || wu == OP_TRAITREF) {
                    so = env_arg(e - 1u, 0u);
                    if (so == UNSET) {
                        return;
                    }
                }
            }
            set_out(slot, so);
            return;
        }
        if (cls == RC_SELF_TY_ALIAS) {
            let di = ld4_g_d0(pay);
            if ((di.y & 0xFFu) == DK_IMPL) {
                set_out(slot, ld_g_out(w + ld_g_wkids(kid0 + nk - 1u)));
                return;
            }
            let gi = ld_g_gident(di.x);
            let gg = ld4_g_ginfo(di.x);
            var tf = 0u;
            if (gg.z != 0u) {
                tf = TF_HAS_PARAM;
            }
            req_type(slot, TK_ADT, pay, gi, tf);
            return;
        }
        if (cls != RC_DEF) {
            set_out(slot, TY_ERROR);
            return;
        }
        let di = ld4_g_d0(pay);
        let dk = di.y & 0xFFu;
        if (dk == DK_STRUCT || dk == DK_UNION || dk == DK_ENUM) {
            let own = ld4_g_ginfo(di.x).x;
            let an = info.x;
            if (an > own || nk != own) {
                set_out(slot, TY_ERROR);
                return;
            }
            var df = 0u;
            var i = an;
            var f = 0u;
            loop {
                if (!(i < nk)) {
                    break;
                }
                if (!fuel_step(&fu, &f, FS_ADT_DEFAULTS, FB_ADT_DEFAULTS)) {
                    break;
                }
                df = df | elem_flags(ld_g_out(kid_node(w, kid0, i, dfirst)));
                i = i + 1u;
            }
            if ((df & TF_HAS_PARAM) != 0u && ld2_g_winst(w).y == NONE) {
                set_out(slot, TY_ERR0 + ERR_DEFAULT_PARAMS);
                return;
            }
            if (nk == 0u) {
                req_type(slot, TK_ADT, pay, EMPTY_LIST, 0u);
                return;
            }
            i = 0u;
            f = 0u;
            loop {
                if (!(i < nk)) {
                    break;
                }
                if (!fuel_step(&fu, &f, FS_ADT_ARGS, FB_ADT_ARGS)) {
                    break;
                }
                st_g_lsc(row_off + i, ld_g_out(kid_node(w, kid0, i, dfirst)));
                i = i + 1u;
            }
            st4_g_treq(slot, vec4<u32>(TK_ADT, pay, 0u, kf));
            req_list(slot, row_off, nk, 3u);
            return;
        }
        if (dk == DK_TY_ALIAS) {
            set_out(slot, ld_g_out(w + ld_g_wkids(kid0 + nk - 1u)));
            return;
        }
        if (dk == DK_TY_PARAM || dk == DK_CONST_PARAM) {
            let e = ld_g_wenv(w);
            if (e == 0u) {
                set_out(slot, ld_g_pout(di.x));
                return;
            }
            let ao = env_arg(e - 1u, ld_g_pidx(di.x));
            if (ao == UNSET) {
                return;
            }
            set_out(slot, ao);
            return;
        }
        if (dk == DK_FOREIGN_TY) {
            req_type(slot, TK_FOREIGN, pay, 0u, 0u);
            return;
        }
        set_out(slot, TY_ERROR);
        return;
    }
    set_out(slot, TY_ERROR);
}

//=== ty_unset_count
@group(0) @binding(0) var<storage, read> g_cact: array<u32>;
@group(0) @binding(1) var<storage, read_write> g_status: array<u32>;

@compute @workgroup_size(256)
fn ty_unset_count(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x == 0u) {
        st_g_status(1u, ld_g_cact(0));
    }
}
