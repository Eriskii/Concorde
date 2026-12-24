// @kernel res_classify
@compute @workgroup_size(256)
fn res_classify(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = ld_n(0u);
    let pr = part_range(n, p_part(), p_parts());
    let k = pr.x + gid.x;
    if (k >= pr.y) { return; }
    var ovf = rfuel(rcap(RES_CAP_CLASSIFY, RES_WIDE_CLASSIFY));
    let i = ld_inode(k);
    let h = ld_head(i);
    let kd = kind_of(h);
    let fl = flags_of(h);
    var root = false;
    if (kd == K_FILE) {
        let c = crate_of_node(p_n_crates(), i, &ovf);
        root = c != NONE && ld4_crates(c).x == i;
    }
    var pn = NONE;
    if (kd != K_FILE) { pn = def_ancestor(i, &ovf); }
    var pk = 0u;
    if (pn != NONE) { pk = kind_of(ld_head(pn)); }
    var ek = pk;
    if (pk == K_EXTERN_BLOCK && (kd == K_FN || kd == K_STATIC || kd == K_TYPE_ALIAS)) {
        let en = def_ancestor(pn, &ovf);
        if (en != NONE) { ek = kind_of(ld_head(en)); } else { ek = 0u; }
    }
    var ctx = 0u;
    if (ek == K_MOD || ek == K_FILE) { ctx = 1u; }
    else if (ek == K_TRAIT) { ctx = 2u; }
    else if (ek == K_ENUM) { ctx = 3u; }
    var is_def = false;
    if (kd == K_FILE) { is_def = root; } else { is_def = kd != K_USE_TREE && is_def_kind(kd); }
    let is_imp = kd == K_USE_TREE && ctx == 1u;
    let is_glob = is_imp && (fl & A_F_GLOB) != 0u;
    let is_cont = is_def && (kd == K_MOD || kd == K_ENUM || kd == K_TRAIT || kd == K_FILE);
    let ctor = (kd == K_STRUCT || kd == K_VARIANT) && (fl & A_F_NAMED) == 0u;
    let name = ld_payload(i);
    var nent = 0u;
    if (kd == K_STRUCT) {
        if (ctx == 1u) { nent = select(1u, 2u, ctor); }
    } else if (kd == K_UNION || kd == K_ENUM || kd == K_TRAIT || kd == K_MOD || kd == K_MACRO2 || kd == K_STATIC) {
        if (ctx == 1u) { nent = 1u; }
    } else if (kd == K_FN || kd == K_TYPE_ALIAS) {
        if (ctx == 1u || ctx == 2u) { nent = 1u; }
    } else if (kd == K_CONST) {
        if ((ctx == 1u || ctx == 2u) && name != SYM_UNDERSCORE) { nent = 1u; }
    } else if (kd == K_MACRO_RULES) {
        if (ctx == 1u) {
            nent = 1u;
            if ((attr_bits(i, &ovf) & DA_MACRO_EXPORT) != 0u) { nent = nent + 1u; }
        }
    } else if (kd == K_VARIANT) {
        if (ctx == 3u) { nent = select(1u, 2u, ctor); }
    } else if (kd == K_EXTERN_CRATE) {
        let nm = find_child(i, K_NAME, &ovf);
        var alv = NONE;
        if (nm != NONE) { alv = ld_payload(nm); }
        if (ctx == 1u && alv != SYM_UNDERSCORE) { nent = 1u; }
    } else if (kd == K_USE_TREE) {
        if (is_imp && !is_glob) { nent = 3u; }
    }
    var fl_out = 0u;
    if (is_def) { fl_out = fl_out | IF_DEF; }
    if (is_imp) { fl_out = fl_out | IF_IMP; }
    if (is_glob) { fl_out = fl_out | IF_GLOB; }
    if (is_cont) { fl_out = fl_out | IF_CONT; }
    fl_out = fl_out | (ctx << IF_CTX_SHIFT) | (nent << IF_NENT_SHIFT);
    if (root) { fl_out = fl_out | IF_ROOT; }
    if (ctor) { fl_out = fl_out | IF_CTOR; }
    st_iflags(k, fl_out);
    st_ipar(k, pn);
    st_s_def(k, select(0u, 1u, is_def));
    st_s_imp(k, select(0u, 1u, is_imp));
    st_s_ent(k, nent);
    if ((ovf.bits & OVF_FUEL) != 0u) { aa_status(ST_FUEL, 1u); }
}

// @kernel res_def_scatter
@compute @workgroup_size(256)
fn res_def_scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pr = part_range(ld_n(0u), p_part(), p_parts());
    let k = pr.x + gid.x;
    if (k >= pr.y) { return; }
    let f = ld_iflags(k);
    if ((f & IF_DEF) == 0u) { return; }
    let d = ld_s_def(k);
    if (ld_parent(0u) == 0x7FFFFFFEu && d == NONE) { return; }
    if (d >= p_defs_cap()) { ao_status(ST_OVERFLOW, 4u); return; }
    var ovf = rfuel(rcap(RES_CAP_DEF_SCATTER, RES_WIDE_DEF_SCATTER));
    let i = ld_inode(k);
    let kd = kind_of(ld_head(i));
    let fl = flags_of(ld_head(i));
    let pn = ld_ipar(k);
    var pk = 0u;
    if (pn != NONE) { pk = kind_of(ld_head(pn)); }
    let assoc = pk == K_TRAIT || pk == K_IMPL;
    var dkind = 0u;
    var name = ld_payload(i);
    if (kd == K_FILE) { dkind = DK_MOD; }
    else if (kd == K_MOD) { dkind = DK_MOD; }
    else if (kd == K_STRUCT) { dkind = DK_STRUCT; }
    else if (kd == K_UNION) { dkind = DK_UNION; }
    else if (kd == K_ENUM) { dkind = DK_ENUM; }
    else if (kd == K_VARIANT) { dkind = DK_VARIANT; }
    else if (kd == K_TRAIT) { dkind = select(DK_TRAIT, DK_TRAIT_ALIAS, (fl & A_F_ALIAS) != 0u); }
    else if (kd == K_TYPE_ALIAS) {
        if (assoc) { dkind = DK_ASSOC_TY; }
        else if (pk == K_EXTERN_BLOCK) { dkind = DK_FOREIGN_TY; }
        else { dkind = DK_TY_ALIAS; }
    }
    else if (kd == K_FN) { dkind = select(DK_FN, DK_ASSOC_FN, assoc); }
    else if (kd == K_CONST) { dkind = select(DK_CONST, DK_ASSOC_CONST, assoc); }
    else if (kd == K_STATIC) { dkind = DK_STATIC; }
    else if (kd == K_IMPL) { dkind = DK_IMPL; name = NONE; }
    else if (kd == K_MACRO_RULES || kd == K_MACRO2) { dkind = DK_MACRO; }
    else if (kd == K_EXTERN_CRATE) {
        dkind = DK_EXTERN_CRATE;
        let nm = find_child(i, K_NAME, &ovf);
        if (nm != NONE) { name = ld_payload(nm); }
    }
    else if (kd == K_EXTERN_BLOCK) { dkind = DK_FOREIGN_MOD; name = NONE; }
    else if (kd == K_FIELD) { dkind = DK_FIELD; }
    else if (kd == K_TYPE_PARAM) { dkind = DK_TY_PARAM; }
    else if (kd == K_CONST_PARAM) { dkind = DK_CONST_PARAM; }
    let krate = crate_of_node(p_n_crates(), i, &ovf);
    if (kd == K_FILE && krate != NONE) { name = ld_cname(krate); }
    var attrs = 0u;
    if (kd != K_FILE) { attrs = attr_bits(i, &ovf); }
    if ((f & IF_CTOR) != 0u) { attrs = attrs | DA_HAS_CTOR; }
    if (((f >> IF_CTX_SHIFT) & 3u) != 0u && ((f >> IF_NENT_SHIFT) & 3u) != 0u) {
        attrs = attrs | DA_IN_TABLE;
    }
    st_dnode(d, i);
    st4_dinfo(d, vec4<u32>(i, dkind | (attrs << 8u), name, krate));
    if ((ovf.bits & OVF_FUEL) != 0u) { aa_status(ST_FUEL, 1u); }
}

// @kernel res_def_parent
fn lower_bound_mf_file(n: u32, key: u32, ovf: ptr<function, RFuel>) -> u32 {
    var lo = 0u;
    var hi = n;
    for (var f = 0u; f < BIN_STEPS && lo < hi; f = f + 1u) {
        if (!rtake(ovf, false)) { break; }
        let mid = (lo + hi) >> 1u;
        if (ld_mf_file(mid) < key) { lo = mid + 1u; } else { hi = mid; }
    }
    return lo;
}

@compute @workgroup_size(256)
fn res_def_parent(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pr = part_range(ld_n(0u), p_part(), p_parts());
    let d = pr.x + gid.x;
    if (d >= pr.y) { return; }
    if (ld_size(0u) == 0x7FFFFFFEu && d == 0xFFFFFFFFu) { return; }
    var ovf = rfuel(rcap(RES_CAP_DEF_PARENT, RES_WIDE_DEF_PARENT));
    let in4 = ld4_dinfo(d);
    let i = in4.x;
    let kd = kind_of(ld_head(i));
    var pn = NONE;
    if (kd != K_FILE) { pn = def_ancestor(i, &ovf); }
    if ((ovf.bits & OVF_FUEL) != 0u) { aa_status(ST_FUEL, 1u); }
    var par = NONE;
    if (pn != NONE) {
        if (kind_of(ld_head(pn)) == K_FILE) {
            let c = crate_of_node(p_n_crates(), pn, &ovf);
            var root = false;
            if (c != NONE) { root = ld4_crates(c).x == pn; }
            if (root) {
                par = def_of_node(ld_n(0u), pn, &ovf);
            } else {
                let j = lower_bound_mf_file(p_n_mf(), pn, &ovf);
                if (j < p_n_mf() && ld_mf_file(j) == pn) {
                    par = def_of_node(ld_n(0u), ld_mf_decl(j), &ovf);
                }
            }
        } else {
            par = def_of_node(ld_n(0u), pn, &ovf);
        }
    }
    st4_d0(d, vec4<u32>(i, in4.y, in4.z, par));
    let dk = in4.y & 0xFFu;
    st_s_cont(d, select(0u, 1u, dk == DK_MOD || dk == DK_ENUM || dk == DK_TRAIT));
}

// @kernel res_def_module
@compute @workgroup_size(256)
fn res_def_module(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pr = part_range(ld_n(0u), p_part(), p_parts());
    let d = pr.x + gid.x;
    if (d >= pr.y) { return; }
    var ovf = rfuel(rcap(RES_CAP_DEF_MODULE, RES_WIDE_DEF_MODULE));
    let info4 = ld4_d0(d);
    let kd = def_kind_of(info4.y);
    let cont = kd == DK_MOD || kd == DK_ENUM || kd == DK_TRAIT;
    var modv = NONE;
    var p = info4.w;
    for (var f = 0u; p != NONE; f = f + 1u) {
        if (!rtake(&ovf, f >= FUEL_DEFS)) {
            aa_status(ST_FUEL, 1u);
            break;
        }
        let pi = ld4_d0(p);
        if (def_kind_of(pi.y) == DK_MOD) {
            modv = ld_s_cont(p);
            break;
        }
        p = pi.w;
    }
    let krate = crate_of_node(p_n_crates(), info4.x, &ovf);
    var c = NONE;
    if (cont) { c = ld_s_cont(d); }
    st4_d1(d, vec4<u32>(modv, c, krate, 0u));
    if (cont) {
        if (c >= p_conts_cap()) { ao_status(ST_OVERFLOW, 8u); return; }
        st_cont_def(c, d);
        st4_cinfo(c, vec4<u32>(d, modv, kd, krate));
    }
}

// @kernel res_croot
@compute @workgroup_size(256)
fn res_croot(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= p_n_crates()) { return; }
    var ovf = rfuel(rcap(RES_CAP_CROOT, RES_WIDE_CROOT));
    let d = def_of_node(ld_n_defs(0u), ld4_crates(c).x, &ovf);
    st_croot_def(c, d);
    var crv = NONE;
    if (d != NONE) { crv = ld4_d1(d).y; }
    st_croot(c, crv);
}

// @kernel res_def_vis
@compute @workgroup_size(256)
fn res_def_vis(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = gid.x;
    if (d >= ld_n(0u)) { return; }
    // Keep the parent binding live (unused by node_vis, bound by the host).
    if (ld_parent(0u) == 0xDEADBEEFu && d == 0xFFFFFFFFu) { return; }
    var ovf = rfuel(RES_CAP_DEF_VIS);
    let info4 = ld4_d0(d);
    let kd = def_kind_of(info4.y);
    let modv = ld4_d1(d).x;
    let par = info4.w;
    var v = 0u;
    if (modv == NONE) {
        v = PUBLIC;
    } else if (kd == DK_TY_PARAM || kd == DK_CONST_PARAM || kd == DK_IMPL || kd == DK_FOREIGN_MOD) {
        v = modv;
    } else if (kd == DK_VARIANT && par != NONE) {
        v = node_vis(ld4_d0(par).x, ld4_d1(par).x, &ovf);
    } else if (kd == DK_FIELD && par != NONE && def_kind_of(ld4_d0(par).y) == DK_VARIANT) {
        let en = ld4_d0(par).w;
        if (en == NONE) { v = modv; }
        else { v = node_vis(ld4_d0(en).x, ld4_d1(en).x, &ovf); }
    } else if ((kd == DK_ASSOC_FN || kd == DK_ASSOC_CONST || kd == DK_ASSOC_TY) && par != NONE
               && def_kind_of(ld4_d0(par).y) == DK_TRAIT) {
        v = node_vis(ld4_d0(par).x, ld4_d1(par).x, &ovf);
    } else if (kd == DK_MACRO && (def_attrs_of(info4.y) & DA_MACRO_EXPORT) != 0u) {
        v = PUBLIC;
    } else {
        v = node_vis(info4.x, modv, &ovf);
    }
    st_dvis(d, v);
    if ((ovf.bits & OVF_FUEL) != 0u) { aa_status(ST_FUEL, 1u); }
}
