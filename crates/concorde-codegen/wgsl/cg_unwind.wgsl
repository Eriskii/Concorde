// WGSL port of cg_unwind in shaders/cg_link.metal. Byte stores use atomic RMW on the enclosing word.

@group(0) @binding(0) var<storage, read> rec: array<u32>;
@group(0) @binding(1) var<storage, read> op_off: array<u32>;
@group(0) @binding(2) var<storage, read> total: array<u32>;
@group(0) @binding(3) var<storage, read> L_buf: array<u32>;
@group(0) @binding(4) var<storage, read_write> file: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read> n_buf: array<u32>;
@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;

fn rec_at(i: u32) -> u32 { return rec[(wgpu_off[0] >> 2u) + i]; }
fn op_off_at(i: u32) -> u32 { return op_off[(wgpu_off[1] >> 2u) + i]; }
fn total_val() -> u32 { return total[wgpu_off[2] >> 2u]; }
fn n_at(i: u32) -> u32 { return n_buf[(wgpu_off[5] >> 2u) + i]; }
fn l_u64(idx: u32) -> U64 {
    let b = (wgpu_off[3] >> 2u) + 2u * idx;
    return U64(L_buf[b], L_buf[b + 1u]);
}
fn store_byte_at(dest: U64, v: u32) {
    let g = u64_add(dest, u64_from32(wgpu_off[4]));
    let wi = u64_shr(g, 2u).lo;
    let sh = (g.lo & 3u) * 8u;
    atomicAnd(&file[wi], ~(0xFFu << sh));
    atomicOr(&file[wi], (v & 0xFFu) << sh);
}

@compute @workgroup_size(256)
fn cg_unwind(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let gid = n_at(2u) + gid3.x;
    if (gid >= n_at(0u)) { return; }
    let r0 = rec_at(4u * gid);
    let r1 = rec_at(4u * gid + 1u);
    let r2 = rec_at(4u * gid + 2u);
    let r3 = rec_at(4u * gid + 3u);
    let kind = r1 & 0xFFu;
    var ox = u64_from32(total_val());
    if (r2 < n_at(1u)) { ox = u64_from32(op_off_at(r2)); }
    let field = select(LF_RO_OFF, LF_LE_OFF, kind == 2u || kind == 3u);
    let dest = u64_add32(l_u64(field), r0);
    if (kind == 0u || kind == 2u) {
        let v = u64_add(l_u64(LF_TEXT_OFF), u64_shl(ox, 2u)).lo;
        for (var i = 0u; i < 4u; i = i + 1u) {
            store_byte_at(u64_add32(dest, i), (v >> (8u * i)) & 0xFFu);
        }
    } else {
        var v = U64(0u, 0u);
        if (kind == 1u) {
            var oy = u64_from32(total_val());
            if (r3 < n_at(1u)) { oy = u64_from32(op_off_at(r3)); }
            v = u64_shl(u64_sub(ox, oy), 2u);
        } else {
            v = u64_add(l_u64(LF_TEXT_OFF), u64_shl(ox, 2u));
        }
        let w = min(r1 >> 8u, 8u);
        for (var i = 0u; i < w; i = i + 1u) {
            var b = u64_shr(v, 7u * i).lo & 0x7Fu;
            if (i + 1u < w) { b = b | 0x80u; }
            store_byte_at(u64_add32(dest, i), b);
        }
    }
}
