// WGSL port of cg_image_patch in shaders/cg_link.metal.
// WebGPU forbids binding the same storage buffer as both read_write and read in one dispatch, so this port reads the
// patch records from the image buffer itself (binding 0) using a word offset in the parameter binding. Byte writes go
// through atomic RMW on the enclosing 32-bit word because patch records may share a word.

@group(0) @binding(0) var<storage, read_write> blob: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read> L_buf: array<u32>;
@group(0) @binding(3) var<storage, read> params: array<u32>;
@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;

fn param(i: u32) -> u32 { return params[(wgpu_off[3] >> 2u) + i]; }
fn blob_word(idx: u32) -> u32 {
    return atomicLoad(&blob[(wgpu_off[0] >> 2u) + idx]);
}
fn l_u64(idx: u32) -> U64 {
    let b = (wgpu_off[2] >> 2u) + 2u * idx;
    return U64(L_buf[b], L_buf[b + 1u]);
}
fn patch_byte(idx: u32, v: u32) {
    let b = wgpu_off[0] + idx;
    let wi = b >> 2u;
    let sh = (b & 3u) * 8u;
    atomicAnd(&blob[wi], ~(0xFFu << sh));
    atomicOr(&blob[wi], (v & 0xFFu) << sh);
}

@compute @workgroup_size(256)
fn cg_image_patch(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let gid = gid3.x;
    if (gid >= param(0u)) { return; }
    let pbase = param(1u) + 4u * gid;
    let p0 = blob_word(pbase);
    let p1 = blob_word(pbase + 1u);
    let p2 = blob_word(pbase + 2u);
    let p3 = blob_word(pbase + 3u);
    let v = u64_add(u64_from32(p3), l_u64(p2));
    let width = p1 & 0xFFu;
    let be = (p1 & 0x100u) != 0u;
    for (var i = 0u; i < width; i = i + 1u) {
        let shift = 8u * select(i, width - 1u - i, be);
        let byte = u64_shr(v, shift).lo & 0xFFu;
        patch_byte(p0 + i, byte);
    }
}
