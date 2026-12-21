// @kernel res_ent_items
@compute @workgroup_size(256)
fn res_ent_items(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pr = part_range(ld_n(0u), p_part(), p_parts());
    let k = pr.x + gid.x;
    if (k >= pr.y) { return; }
    if (ld_parent(0u) == 0x7FFFFFFEu && k == 0xFFFFFFFFu) { return; }
    let f = ld_iflags(k);
    let nent = (f >> IF_NENT_SHIFT) & 3u;
    if ((f & IF_DEF) == 0u || nent == 0u) { return; }
    var ovf = rfuel(rcap(RES_CAP_ENT_ITEMS, RES_WIDE_ENT_ITEMS));
    let d = ld_s_def(k);
    let e = ld_s_ent(k);
    let info4 = ld4_d0(d);
    let kd = def_kind_of(info4.y);
    let node = info4.x;
    var par = info4.w;
    if (par != NONE && def_kind_of(ld4_d0(par).y) == DK_FOREIGN_MOD) { par = ld4_d0(par).w; }
    let krate = ld4_d1(d).z;
    var cont = NONE;
    if (par != NONE) { cont = ld4_d1(par).y; }
    if (cont == NONE || e + nent > p_entries_cap()) {
        ao_status(ST_OVERFLOW, select(16u, 64u, cont == NONE));
        return;
    }
    let name = info4.z;
    let vis = ld_dvis(d);
    var ns0 = NS_TYPE;
    var res0 = res_make(RC_DEF, d);
    if (kd == DK_FN || kd == DK_CONST || kd == DK_STATIC || kd == DK_ASSOC_FN || kd == DK_ASSOC_CONST) {
        ns0 = NS_VALUE;
    } else if (kd == DK_MACRO) {
        ns0 = NS_MACRO;
    } else if (kd == DK_EXTERN_CRATE) {
        let src = ld_payload(node);
        var tgt = NONE;
        if (src == SYM_SELF_LOWER) { tgt = krate; }
        else { tgt = ext_lookup(p_n_ext(), krate, src, &ovf); }
        var rd = NONE;
        if (tgt != NONE) { rd = ld_croot_def(tgt); }
        if (tgt != NONE && (par == NONE || ld4_d0(par).w == NONE)) {
            let row = aa_status(ST_DYN_EXT, 1u);
            if (row < p_dyn_cap()) { st4_dyn_ext(row, vec4<u32>(krate, info4.z, tgt, 0u)); }
            else { ao_status(ST_OVERFLOW, 32u); }
        }
        if (rd == NONE) {
            aa_status(ST_UNRESOLVED, 1u);
            res0 = ABSENT;
        } else {
            res0 = res_make(RC_DEF, rd);
        }
    }
    let rules = kd == DK_MACRO && kind_of(ld_head(node)) == K_MACRO_RULES;
    if (rules) {
        st2_ekey(e, ent_key(cont, NS_MACRO, name, p_sym_bits()));
        st_eval(e, res0);
        var ev = ld_croot(krate);
        if (nent > 1u) { ev = PUBLIC; }
        st_evis(e, ev);
        if (nent > 1u) {
            st2_ekey(e + 1u, ent_key(ld_croot(krate), NS_MACRO, name, p_sym_bits()));
            st_eval(e + 1u, res0);
            st_evis(e + 1u, PUBLIC);
        }
        return;
    }
    st2_ekey(e, ent_key(cont, ns0, name, p_sym_bits()));
    st_eval(e, res0);
    st_evis(e, vis);
    if (nent > 1u) {
        var cv = vis;
        if (kd == DK_STRUCT) {
            let fields = find_child(node, K_FIELDS, &ovf);
            if (fields != NONE) {
                let modv = ld4_d1(d).x;
                let end = fields + ld_size(fields);
                var fld_n = 0u;
                for (var c = fields + 1u; c < end; c = c + ld_size(c)) {
                    fld_n = fld_n + 1u;
                    if (!rtake(&ovf, fld_n > FUEL_KIDS)) { break; }
                    if (kind_of(ld_head(c)) != K_FIELD) { continue; }
                    if (p_has_dead() != 0u && ld_dead(c) != 0u) { continue; }
                    cv = vis_min(cv, node_vis(c, modv, &ovf), &ovf);
                }
            }
            if ((def_attrs_of(info4.y) & DA_NON_EXHAUSTIVE) != 0u && cv == PUBLIC) { cv = ld_croot(krate); }
        }
        st2_ekey(e + 1u, ent_key(cont, NS_VALUE, name, p_sym_bits()));
        st_eval(e + 1u, res0);
        st_evis(e + 1u, cv);
    }
    if ((ovf.bits & OVF_FUEL) != 0u) { aa_status(ST_FUEL, 1u); }
}

// @kernel res_ent_post
@compute @workgroup_size(256)
fn res_ent_post(@builtin(global_invocation_id) gid: vec3<u32>) {
    let e = gid.x;
    let n = ld_n(0u);
    if (e >= n) { return; }
    let o = ld_perm(e);
    st_eval(e, ld_pre_val(o));
    st_evis(e, ld_pre_vis(o));
    st_epos(o, e);
    let sh = p_sym_bits() + 2u;
    let key = ld2_ekey(e);
    let c = key_shr_low(key, sh);
    if (e == 0u) {
        as_seg(2u * c, e);
    } else if (key_shr_low(ld2_ekey(e - 1u), sh) != c) {
        as_seg(2u * c, e);
    }
    if (e + 1u == n) {
        as_seg(2u * c + 1u, e + 1u);
    } else if (key_shr_low(ld2_ekey(e + 1u), sh) != c) {
        as_seg(2u * c + 1u, e + 1u);
    }
    if (e > 0u && key_eq(ld2_ekey(e - 1u), key)) { aa_status(ST_DUPLICATES, 1u); }
}

// @kernel res_synth_entries
@compute @workgroup_size(1)
fn res_synth_entries(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x != 0u) { return; }
    var ovf = rfuel(rcap(RES_CAP_SYNTH, RES_WIDE_SYNTH));
    var e = ld_counts(SLOT_ENTRIES);
    let nc = p_n_crates();
    for (var c = 0u; c < nc; c = c + 1u) {
        if (!rtake(&ovf, false)) { break; }
        let flags = ld4_crates(c).w;
        let no_core = (flags & 256u) != 0u;
        let no_std = (flags & 512u) != 0u;
        if (no_core) { continue; }
        let name = select(ld_wk_inject(1u), ld_wk_inject(0u), no_std);
        if (name == NONE) { continue; }
        let tgt = ext_lookup(p_n_ext(), c, name, &ovf);
        if (tgt == NONE || e >= p_entries_cap()) { continue; }
        st2_ekey(e, ent_key(ld_croot(c), NS_TYPE, name, p_sym_bits()));
        st_eval(e, res_make(RC_DEF, ld_croot_def(tgt)));
        st_evis(e, ld_croot(c));
        e = e + 1u;
    }
    st_counts(SLOT_ENTRIES, e);
}
