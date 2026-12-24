// WGSL port of tokens.metal `syn_files_balance`.

@group(0) @binding(0) var<storage, read> dep_b: array<u32>;
@group(0) @binding(1) var<storage, read> file_tok_b: array<u32>;
@group(0) @binding(2) var<storage, read_write> file_err: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read> nf_buf: array<u32>;
@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;

@compute @workgroup_size(64)
fn syn_files_balance(@builtin(global_invocation_id) gid: vec3<u32>) {
    let f = gid.x;
    let n_files = nf_buf[wgpu_off[3] >> 2u];
    if (f >= n_files) { return; }
    let ft = file_tok_b[(wgpu_off[1] >> 2u) + f];
    let dep0 = dep_b[(wgpu_off[0] >> 2u) + ft];
    let dep1 = dep_b[(wgpu_off[0] >> 2u) + file_tok_b[(wgpu_off[1] >> 2u) + f + 1u]];
    if (dep0 != dep1) {
        atomicMin(&file_err[(wgpu_off[2] >> 2u) + f], ft | 0x80000000u);
    }
}
