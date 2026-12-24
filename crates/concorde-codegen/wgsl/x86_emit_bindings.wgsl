// Bindings for x86_emit (port of shaders/cg_x86.metal).

@group(0) @binding(0) var<storage, read> ops: array<u32>;
@group(0) @binding(1) var<storage, read> op_byte_off: array<u32>;
@group(0) @binding(2) var<storage, read> lut_u32: array<u32>;
@group(0) @binding(3) var<storage, read> meta_buf: array<u32>;
@group(0) @binding(4) var<storage, read> holes: array<u32>;
@group(0) @binding(5) var<storage, read> sbytes: array<u32>;
@group(0) @binding(6) var<storage, read> block_first: array<u32>;
@group(0) @binding(7) var<storage, read> func_first: array<u32>;
@group(0) @binding(8) var<storage, read> L_buf: array<u32>;
@group(0) @binding(9) var<storage, read_write> code_out: array<atomic<u32>>;
@group(0) @binding(10) var<storage, read_write> status: array<atomic<u32>>;
@group(0) @binding(11) var<storage, read> counts_buf: array<u32>;
@group(0) @binding(12) var<storage, read> op_live: array<u32>;
@group(0) @binding(13) var<storage, read> base_gid_buf: array<u32>;
@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;

fn ops_at(i: u32) -> u32 { return ops[(wgpu_off[0] >> 2u) + i]; }
fn op_byte_off_at(i: u32) -> u32 { return op_byte_off[(wgpu_off[1] >> 2u) + i]; }
fn lut_at(i: u32) -> u32 { return lut_u32[(wgpu_off[2] >> 2u) + i]; }
fn meta_at(i: u32) -> u32 { return meta_buf[(wgpu_off[3] >> 2u) + i]; }
fn holes_at(i: u32) -> u32 { return holes[(wgpu_off[4] >> 2u) + i]; }
fn sbyte_at(i: u32) -> u32 {
    let b = wgpu_off[5] + i;
    let w = sbytes[b >> 2u];
    return (w >> ((b & 3u) * 8u)) & 0xFFu;
}
fn block_first_at(i: u32) -> u32 { return block_first[(wgpu_off[6] >> 2u) + i]; }
fn func_first_at(i: u32) -> u32 { return func_first[(wgpu_off[7] >> 2u) + i]; }
fn l_u64(idx: u32) -> U64 {
    let b = (wgpu_off[8] >> 2u) + 2u * idx;
    return U64(L_buf[b], L_buf[b + 1u]);
}
fn status_max(idx: u32, v: u32) { atomicMax(&status[(wgpu_off[10] >> 2u) + idx], v); }
fn counts_at(i: u32) -> u32 { return counts_buf[(wgpu_off[11] >> 2u) + i]; }
fn live_word(i: u32) -> u32 { return op_live[(wgpu_off[12] >> 2u) + i]; }
fn base_gid_val() -> u32 { return base_gid_buf[wgpu_off[13] >> 2u]; }

fn store_code_byte(pos: u32, v: u32) {
    let b = wgpu_off[9] + pos;
    let wi = b >> 2u;
    let sh = (b & 3u) * 8u;
    atomicAnd(&code_out[wi], ~(0xFFu << sh));
    atomicOr(&code_out[wi], (v & 0xFFu) << sh);
}
