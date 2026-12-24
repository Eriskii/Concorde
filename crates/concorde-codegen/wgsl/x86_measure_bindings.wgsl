// Bindings for x86_measure (port of shaders/cg_x86.metal).

@group(0) @binding(0) var<storage, read> ops: array<u32>;
@group(0) @binding(1) var<storage, read> lut_u32: array<u32>;
@group(0) @binding(2) var<storage, read> meta_buf: array<u32>;
@group(0) @binding(3) var<storage, read_write> sizes: array<u32>;
@group(0) @binding(4) var<storage, read> counts_buf: array<u32>;
@group(0) @binding(5) var<storage, read> op_live: array<u32>;
@group(0) @binding(6) var<storage, read> base_gid_buf: array<u32>;
@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;

fn ops_at(i: u32) -> u32 { return ops[(wgpu_off[0] >> 2u) + i]; }
fn lut_at(i: u32) -> u32 { return lut_u32[(wgpu_off[1] >> 2u) + i]; }
fn meta_at(i: u32) -> u32 { return meta_buf[(wgpu_off[2] >> 2u) + i]; }
fn sizes_set(i: u32, v: u32) { sizes[(wgpu_off[3] >> 2u) + i] = v; }
fn counts_at(i: u32) -> u32 { return counts_buf[(wgpu_off[4] >> 2u) + i]; }
fn live_word(i: u32) -> u32 { return op_live[(wgpu_off[5] >> 2u) + i]; }
fn base_gid_val() -> u32 { return base_gid_buf[wgpu_off[6] >> 2u]; }

fn store_code_byte(pos: u32, v: u32) {
    // Measurement only counts bytes; it never writes code.
}
