// WGSL port of cg_layout in shaders/cg_link.metal (Stage 3 layout).

@group(0) @binding(0) var<storage, read> total: array<u32>;
@group(0) @binding(1) var<storage, read> op_off: array<u32>;
@group(0) @binding(2) var<storage, read> func_first: array<u32>;
@group(0) @binding(3) var<storage, read> params: array<u32>;
@group(0) @binding(4) var<storage, read_write> L_buf: array<u32>;
@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;

fn p_at(i: u32) -> u32 { return params[(wgpu_off[3] >> 2u) + i]; }
fn l_store(idx: u32, v: U64) {
    let b = (wgpu_off[4] >> 2u) + 2u * idx;
    L_buf[b] = v.lo;
    L_buf[b + 1u] = v.hi;
}
fn align_up(v: U64, a: u32) -> U64 {
    return u64_and(u64_add32(v, a - 1u), U64(~(a - 1u), 0xFFFFFFFFu));
}
fn max_u64(a: U64, b: U64) -> U64 {
    if (u64_lt(a, b)) { return b; }
    return a;
}

@compute @workgroup_size(1)
fn cg_layout(@builtin(global_invocation_id) gid3: vec3<u32>) {
    if (gid3.x != 0u) { return; }
    let nwords = u64_from32(total[(wgpu_off[0] >> 2u)]);
    let text_off = u64_from32(p_at(2u));
    let ro_off = align_up(u64_add(text_off, u64_shl(nwords, 2u)), 16u);
    let ts = align_up(u64_add(ro_off, u64_from32(p_at(3u))), 0x4000u);
    let got = u64_from32(p_at(7u));
    let data_off = u64_add(ts, max_u64(got, U64(0x4000u, 0u)));
    let ds = align_up(max_u64(u64_from32(p_at(4u)), U64(1u, 0u)), 0x4000u);
    let le_off = u64_add(data_off, ds);
    let sig_off = u64_add32(le_off, p_at(8u));
    let nslots = u64_shr(u64_add32(sig_off, 4095u), 12u);
    let cd_len = u64_add(u64_from32(p_at(6u)), u64_shl(nslots, 5u));
    let sb_len = u64_add32(cd_len, 20u);
    let sig_size = align_up(sb_len, 16u);
    let file_size = u64_add(sig_off, sig_size);
    let le_size = u64_sub(file_size, le_off);

    l_store(LF_ZERO, U64(0u, 0u));
    l_store(LF_TEXT_OFF, text_off);
    l_store(LF_TEXT_WORDS, nwords);
    l_store(LF_TEXT_VM, u64_add(U64(0u, 1u), text_off)); // VM_BASE = 0x1_0000_0000
    l_store(LF_RO_OFF, ro_off);
    l_store(LF_RODATA_VM, u64_add(U64(0u, 1u), ro_off));
    l_store(LF_TS, ts);
    l_store(LF_GOT_OFF, ts);
    l_store(LF_GOT_VM, u64_add(U64(0u, 1u), ts));
    l_store(LF_DATA_OFF, data_off);
    l_store(LF_DATA_VM, u64_add(U64(0u, 1u), data_off));
    l_store(LF_DS, ds);
    l_store(LF_LE_OFF, le_off);
    l_store(LF_LE_VM, u64_add(U64(0u, 1u), le_off));
    l_store(LF_STR_OFF, u64_add32(le_off, p_at(5u)));
    l_store(LF_SIG_OFF, sig_off);
    l_store(LF_NSLOTS, nslots);
    l_store(LF_CD_LEN, cd_len);
    l_store(LF_SB_LEN, sb_len);
    l_store(LF_SIG_SIZE, sig_size);
    l_store(LF_FILE_SIZE, file_size);
    l_store(LF_LE_SIZE, le_size);
    l_store(LF_LE_VMSIZE, align_up(le_size, 0x4000u));

    var ef = 0u;
    if (p_at(1u) < p_at(9u)) {
        ef = func_first[(wgpu_off[2] >> 2u) + p_at(1u)];
    }
    var eoff = 0u;
    if (ef < p_at(0u)) {
        eoff = op_off[(wgpu_off[1] >> 2u) + ef];
    }
    l_store(LF_ENTRY_OFF, u64_add(text_off, u64_shl(u64_from32(eoff), 2u)));
    l_store(LF_TEXT_SECT_SIZE, u64_shl(nwords, 2u));
    l_store(LF_HASH_OFF, u64_from32(p_at(6u)));
}
