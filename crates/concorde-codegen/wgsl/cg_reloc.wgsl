// WGSL port of cg_reloc in shaders/cg_link.metal.

@group(0) @binding(0) var<storage, read> rel: array<u32>;
@group(0) @binding(1) var<storage, read> op_off: array<u32>;
@group(0) @binding(2) var<storage, read> func_first: array<u32>;
@group(0) @binding(3) var<storage, read> L_buf: array<u32>;
@group(0) @binding(4) var<storage, read_write> file: array<u32>;
@group(0) @binding(5) var<storage, read> n_buf: array<u32>;
@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;

fn rel_at(i: u32) -> u32 { return rel[(wgpu_off[0] >> 2u) + i]; }
fn op_off_at(i: u32) -> u32 { return op_off[(wgpu_off[1] >> 2u) + i]; }
fn func_first_at(i: u32) -> u32 { return func_first[(wgpu_off[2] >> 2u) + i]; }
fn n_at(i: u32) -> u32 { return n_buf[(wgpu_off[5] >> 2u) + i]; }
fn l_u64(idx: u32) -> U64 {
    let b = (wgpu_off[3] >> 2u) + 2u * idx;
    return U64(L_buf[b], L_buf[b + 1u]);
}
fn file_set(idx: u32, v: u32) { file[(wgpu_off[4] >> 2u) + idx] = v; }

@compute @workgroup_size(256)
fn cg_reloc(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let gid = n_at(3u) + gid3.x;
    if (gid >= n_at(0u)) { return; }
    let r0 = rel_at(4u * gid);
    let r1 = rel_at(4u * gid + 1u);
    let r2 = rel_at(4u * gid + 2u);
    let r3 = rel_at(4u * gid + 3u);
    let kind = r1 & 0xFFu;
    let next = r1 >> 8u;
    var ff = 0u;
    if (r2 < n_at(1u)) { ff = func_first_at(r2); }
    var base = U64(0u, 0u);
    if (kind == 0u) {
        var oo = 0u;
        if (ff < n_at(2u)) { oo = op_off_at(ff); }
        base = u64_add(l_u64(LF_TEXT_VM), u64_shl(u64_from32(oo), 2u));
    } else if (kind == 1u) {
        base = u64_add32(l_u64(LF_RODATA_VM), r2);
    } else {
        base = u64_add32(l_u64(LF_DATA_VM), r2);
    }
    let v = u64_or(u64_and(u64_add32(base, r3), U64(0xFFFFFFFFu, 0xFu)),
                   u64_shl(u64_from32(next), 51u));
    let dest = u64_shr(u64_add32(l_u64(LF_DATA_OFF), r0), 2u).lo;
    file_set(dest, v.lo);
    file_set(dest + 1u, v.hi);
}
