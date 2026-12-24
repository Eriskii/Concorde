// @kernel res_imp_scatter
@compute @workgroup_size(256)
fn res_imp_scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= ld_n(0u)) { return; }
    if ((ld_iflags(k) & IF_IMP) != 0u) { st_imp_item(ld_s_imp(k), k); }
}

// @kernel res_imp_count
@compute @workgroup_size(256)
fn res_imp_count(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = gid.x;
    if (j >= ld_n(0u)) { return; }
    var ovf = rfuel(RES_CAP_IMP_COUNT);
    let leaf = ld_inode(ld_imp_item(j));
    var drop = 0u;
    var rg = 0u;
    let nseg = imp_seg_count(leaf, &drop, &rg, &ovf);
    st_s_seg(j, nseg);
    if ((ovf.bits & OVF_FUEL) != 0u) { aa_status(ST_FUEL, 1u); }
}

// @kernel res_imp_emit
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

fn scope_def_of(n_defs: u32, pn: u32, ovf: ptr<function, RFuel>) -> u32 {
    if (pn == NONE) { return NONE; }
    if (kind_of(ld_head(pn)) == K_FILE) {
        let c = crate_of_node(p_n_crates(), pn, ovf);
        if (c != NONE && ld4_crates(c).x == pn) { return def_of_node(n_defs, pn, ovf); }
        let j = lower_bound_mf_file(p_n_mf(), pn, ovf);
        var ret = NONE;
        if (j < p_n_mf() && ld_mf_file(j) == pn) { ret = def_of_node(n_defs, ld_mf_decl(j), ovf); }
        return ret;
    }
    return def_of_node(n_defs, pn, ovf);
}

@compute @workgroup_size(256)
fn res_imp_emit(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pr = part_range(ld_n(0u), p_part(), p_parts());
    let j = pr.x + gid.x;
    if (j >= pr.y) { return; }
    var ovf = rfuel(rcap(RES_CAP_IMP_EMIT, RES_WIDE_IMP_EMIT));
    let k = ld_imp_item(j);
    let leaf = ld_inode(k);
    let ik = p_n_crates() + j;
    let n_defs = ld_counts(SLOT_DEFS);
    var chain: array<u32, 16>;
    var use_node = 0u;
    let depth = tree_chain(leaf, &chain, &use_node);
    var drop = 0u;
    var rg = 0u;
    let nseg = imp_seg_count(leaf, &drop, &rg, &ovf);
    var krate = crate_of_node(p_n_crates(), leaf, &ovf);
    if (krate == NONE) { krate = 0u; }
    let sd = scope_def_of(n_defs, ld_ipar(k), &ovf);
    var modv = NONE;
    if (sd != NONE) { modv = ld4_d1(sd).y; }
    var vis = PUBLIC;
    if (modv != NONE && use_node != NONE) { vis = node_vis(use_node, modv, &ovf); }
    let lflags = flags_of(ld_head(leaf));
    let glob = (lflags & A_F_GLOB) != 0u;
    let alv = ld_payload(leaf);
    var flags = 0u;
    if (glob) { flags = flags | IMP_GLOB; }
    if (drop != 0u) { flags = flags | IMP_SELF_IMPORT; }
    if (glob && use_node != NONE && (attr_bits(use_node, &ovf) & DA_PRELUDE_IMPORT) != 0u) {
        flags = flags | IMP_PRELUDE;
        ao_explicit_pre(krate, 1u);
    }
    if (krate != NONE && (ld4_crates(krate).w & 3u) == 0u) { flags = flags | IMP_EDITION_2015; }
    let off = p_n_crates() * 4u + ld_s_seg(j);
    if (off + nseg > p_n_crates() * 4u + p_imports_cap() * 8u) {
        ao_explicit_pre(p_n_crates(), 128u);
        return;
    }
    var w = 0u;
    var last_sym = NONE;
    if (rg != 0u) {
        st_segw(off + w, SEG_ROOT);
        w = w + 1u;
    }
    for (var ci = depth; ci > 0u; ci = ci - 1u) {
        let t = chain[ci - 1u];
        let nsegs = tree_segs(t, &ovf);
        var c = t + 1u;
        var q = 0u;
        while (q < nsegs) {
            if (!rtake(&ovf, false)) { break; }
            if (ci == 1u && q + 1u == nsegs && drop != 0u) {
                q = q + 1u;
                c = c + ld_size(c);
                continue;
            }
            st_segw(off + w, seg_word(krate, c, p_has_hyg()));
            w = w + 1u;
            last_sym = ld_payload(c);
            q = q + 1u;
            c = c + ld_size(c);
        }
    }
    var name = NONE;
    var gens = false;
    if (!glob) {
        if (alv != NONE) {
            if (alv == SYM_UNDERSCORE) {
                gens = true;
                flags = flags | IMP_UNDERSCORE;
            } else {
                name = alv;
            }
        } else if (last_sym == NONE || last_sym == SYM_CRATE || last_sym == SYM_SELF_LOWER
                   || last_sym == SYM_SUPER || last_sym == SYM_SELF_UPPER) {
            gens = true;
        } else {
            name = last_sym;
        }
        if (gens) { name = p_n_syms() + ik; }
    }
    if ((ovf.bits & OVF_FUEL) != 0u) { ao_explicit_pre(p_n_crates(), 256u); }
    st4_imp0(ik, vec4<u32>(flags, modv, vis, name));
    var ebase = NONE;
    if (!glob) { ebase = ld_s_ent(k); }
    st4_imp1(ik, vec4<u32>(off, w, ebase, krate));
    st4_imp2(ik, vec4<u32>(leaf, use_node, 0u, 0u));
    if (!glob) {
        for (var ns = 0u; ns < 3u; ns = ns + 1u) {
            st2_ekey(ebase + ns, ent_key(modv, ns, name, p_sym_bits()));
            var ev = 0u;
            if (drop != 0u && ns != NS_TYPE) { ev = ABSENT; }
            st_eval(ebase + ns, ev);
            st_evis(ebase + ns, vis);
        }
    }
}

// @kernel res_glob_flag
@compute @workgroup_size(256)
fn res_glob_flag(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = gid.x;
    if (j >= ld_n(0u)) { return; }
    let ik = p_n_crates() + j;
    let f = ld4_imp0(ik).x;
    let v = select(0u, 1u, (f & IMP_GLOB) != 0u && (f & IMP_PRELUDE) == 0u);
    st_s_glob(j, v);
}

// @kernel res_glob_emit
@compute @workgroup_size(256)
fn res_glob_emit(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = gid.x;
    if (j >= ld_n(0u)) { return; }
    let ik = p_n_crates() + j;
    let i0 = ld4_imp0(ik);
    if ((i0.x & IMP_GLOB) == 0u || (i0.x & IMP_PRELUDE) != 0u) { return; }
    let g = ld_s_glob(j);
    st2_gkey(g, vec2<u32>(i0.y, 0u));
    st_gval(g, ik);
}

// @kernel res_glob_seg
@compute @workgroup_size(256)
fn res_glob_seg(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = gid.x;
    let n = ld_n(0u);
    if (g >= n) { return; }
    let kg = ld2_gkey(g);
    let c = kg.x;
    let ik = ld_gval(g);
    let i0 = ld4_imp0(ik);
    st4_glob0(g, vec4<u32>(c, i0.z, ik, 0u));
    st_gp_of_imp(ik, g);
    var same_prev = false;
    if (g > 0u) { same_prev = ld2_gkey(g - 1u).x == c; }
    if (!(g > 0u && same_prev)) { as_gseg(2u * c, g); }
    var same_next = false;
    if (g + 1u < n) { same_next = ld2_gkey(g + 1u).x == c; }
    if (!(g + 1u < n && same_next)) { as_gseg(2u * c + 1u, g + 1u); }
}

// @kernel res_prelude_init
@compute @workgroup_size(256)
fn res_prelude_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= p_n_crates()) { return; }
    let s = ld4_synth(c);
    let has_explicit = al_explicit_pre(c) != 0u;
    var flags = s.x | IMP_GLOB | IMP_PRELUDE;
    if (has_explicit) { flags = flags | IMP_INACTIVE; }
    st4_imp0(c, vec4<u32>(flags, ld_croot(c), PUBLIC, NONE));
    st4_imp1(c, vec4<u32>(c * 4u, s.y, NONE, c));
    let none = (s.x & IMP_INACTIVE) != 0u && !has_explicit;
    var cp = 0u;
    if (none) { cp = NONE; }
    as_cprelude(c, cp);
}
