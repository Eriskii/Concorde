// @kernel res_head_count
@compute @workgroup_size(64)
fn res_head_count(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = ld_np(0u);
    let pr = part_range(n, ld_np(1u), ld_np(2u));
    let tid = pr.x + gid.x;
    if (tid >= pr.y) { return; }
    var ovf = rfuel(RES_CAP_HEAD_COUNT);
    let t = ld_bodies(n + tid);
    let b = ld_bodies(t);
    let end = b + ld_size(b);
    var cnt = 0u;
    var f = 0u;
    var i = b + 1u;
    while (i < end) {
        f = f + 1u;
        if (!rtake(&ovf, f > FUEL_WALK)) { break; }
        let k = kind_of(ld_head(i));
        if (k == K_FN_BODY || k == K_CONST_INIT || (ld_flags(i) & 1u) != 0u) {
            i = i + ld_size(i);
            continue;
        }
        if (k == K_TY_PATH || k == K_TRAIT_BOUND) { cnt = cnt + 1u; }
        i = i + 1u;
    }
    st_counts(t, cnt);
    st_counts(n + 1u + t, 0u);
    if ((ovf.bits & OVF_FUEL) != 0u) { ao_cstat(0u, BST_FUEL); }
}

// @kernel res_head_paths
@compute @workgroup_size(32)
fn res_head_paths(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nb = p_n_bodies();
    let pr = part_range(nb, p_part(), p_parts());
    let tid = pr.x + gid.x;
    if (tid >= pr.y) { return; }
    var ovf = rfuel(rcap(RES_CAP_HEAD_PATHS, RES_WIDE_HEAD_PATHS));
    let out_cap = p_out_cap();
    let bi = ld_bodies(nb + tid);
    let b = ld_bodies(bi);
    let end = b + ld_size(b);
    var out = ld_boff(bi);
    let out_end = ld_boff(bi + 1u);
    if (out == out_end) {
        st4_bout(out_cap + bi, vec4<u32>(0u, 0u, 0u, 0u));
        return;
    }
    let n_defs = p_n_defs();
    let hy = p_has_hyg();
    let n_ctx = p_n_ctx();
    var st = 0u;
    var up = ld_parent(b);
    var fu = 0u;
    while (up != NONE) {
        if (is_def_kind(kind_of(ld_head(up)))) { break; }
        fu = fu + 1u;
        if (!rtake(&ovf, fu > FUEL_UP)) {
            up = NONE;
            break;
        }
        up = ld_parent(up);
    }
    var d = NONE;
    if (up != NONE) { d = def_of_node0(n_defs, up, &ovf); }
    if (d == NONE) {
        var rz = out;
        while (rz < out_end) {
            if (!rtake(&ovf, false)) { break; }
            st4_bout(rz, vec4<u32>(0u, 0u, 0u, 0u));
            rz = rz + 1u;
        }
        st4_bout(out_cap + bi, vec4<u32>(st | BST_OWNER | status_of(&ovf), 0u, 0u, 0u));
        return;
    }
    var m = ld4_d1(d).x;
    let cr = ld4_d1(d).z;
    if (m == NONE) { m = ld4_d1(d).y; }
    let ed = ld4_crates(cr).w & 3u;
    var blocks: array<vec2<u32>, 16>;
    var nb_b = 0u;
    var nested_until = 0u;
    var nested_def = NONE;
    var nc: NameCache;
    var sw: array<u32, 16>;
    for (var q = 0u; q < NAME_CACHE; q = q + 1u) {
        nc.key[q] = vec4<u32>(NONE, NONE, NONE, NONE);
        nc.val[q] = vec2<u32>(0u, 0u);
    }
    {
        var anc: array<vec2<u32>, 16>;
        var na = 0u;
        var q = ld_parent(up);
        var fa = 0u;
        while (q != NONE && na < BODY_BLOCKS) {
            fa = fa + 1u;
            if (!rtake(&ovf, fa > FUEL_UP)) { break; }
            if (kind_of(ld_head(q)) == K_MOD) { break; }
            if (kind_of(ld_head(q)) == K_E_BLOCK) {
                let bm = block_scope_mask(q, &ovf);
                if (bm != 0u) {
                    anc[na] = vec2<u32>(q, bm);
                    na = na + 1u;
                }
            }
            q = ld_parent(q);
        }
        if (na == BODY_BLOCKS && q != NONE) { st = st | BST_BLOCKS; }
        for (var r = na; r > 0u; r = r - 1u) {
            blocks[nb_b] = anc[r - 1u];
            nb_b = nb_b + 1u;
        }
    }
    var fw = 0u;
    var i = b + 1u;
    while (i < end) {
        fw = fw + 1u;
        if (!rtake(&ovf, fw > FUEL_WALK)) { break; }
        let k = kind_of(ld_head(i));
        if (k == K_FN_BODY || k == K_CONST_INIT || (ld_flags(i) & 1u) != 0u) {
            i = i + ld_size(i);
            continue;
        }
        while (nb_b > 0u) {
            let top = blocks[nb_b - 1u];
            if (!(i >= top.x + ld_size(top.x))) { break; }
            nb_b = nb_b - 1u;
        }
        if (is_def_kind(k) && k != K_TYPE_PARAM && k != K_CONST_PARAM && k != K_FIELD && k != K_VARIANT
            && k != K_MACRO_RULES) {
            nested_until = max(nested_until, i + ld_size(i));
            nested_def = def_of_node0(n_defs, i, &ovf);
        }
        let nested = i < nested_until;
        var dd = d;
        if (nested && nested_def != NONE) { dd = nested_def; }
        if (k == K_E_BLOCK) {
            let bm = block_scope_mask(i, &ovf);
            if (bm != 0u) {
                if (nb_b < BODY_BLOCKS) {
                    blocks[nb_b] = vec2<u32>(i, bm);
                    nb_b = nb_b + 1u;
                } else {
                    st = st | BST_BLOCKS;
                }
            }
            i = i + 1u;
            continue;
        }
        if (!(k == K_TY_PATH || k == K_TRAIT_BOUND)) {
            i = i + 1u;
            continue;
        }
        var wd: Words;
        node_words(i, k, cr, &sw, &wd, &ovf);
        var mmd = m;
        var nbd = nb_b;
        if (nested && nested_def != NONE) {
            let dm = ld4_d1(nested_def).x;
            if (dm != NONE && dm != m) {
                mmd = dm;
                nbd = 0u;
            }
        }
        var o = resolve_words(n_defs, &sw, &wd, 0u, &nc, &blocks, nbd, d, dd, mmd, cr, ed, &ovf);
        o = def_site(n_defs, &sw, &wd, i, k, dd, mmd, n_ctx, o, &ovf);
        if (o.rest > PF_REST_MASK) { o.rest = PF_REST_MASK; }
        if (out < out_end) {
            st4_bout(out, vec4<u32>(i, o.res, o.flags | o.rest, 0u));
            out = out + 1u;
        } else {
            st = st | BST_OUT;
        }
        i = i + 1u;
    }
    var rr = out;
    while (rr < out_end) {
        if (!rtake(&ovf, false)) { break; }
        st4_bout(rr, vec4<u32>(0u, 0u, 0u, 0u));
        rr = rr + 1u;
    }
    st4_bout(out_cap + bi, vec4<u32>(st | status_of(&ovf), 0u, 0u, 0u));
}
