// Symbol table initialization. Port of lex_tab_init in shaders/intern.metal.

@group(0) @binding(0) var<storage, read_write> tab_ref_buf: array<u32>;
@group(0) @binding(1) var<storage, read_write> tab_first_buf: array<u32>;
@group(0) @binding(2) var<storage, read_write> tab_id_buf: array<u32>;
@group(0) @binding(3) var<storage, read> cap_buf: array<u32>;
@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;

@compute @workgroup_size(256)
fn lex_tab_init(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let gid = gid3.x;
    let cap = cap_buf[wgpu_off[3u] >> 2u];
    if (gid < cap) {
        tab_ref_buf[(wgpu_off[0u] >> 2u) + gid] = EMPTY;
        tab_first_buf[(wgpu_off[1u] >> 2u) + gid] = EMPTY;
        tab_id_buf[(wgpu_off[2u] >> 2u) + gid] = EMPTY;
    }
}
