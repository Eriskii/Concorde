// Bindings of lex_main. Metal buffer indices are preserved; @binding(31) carries host byte offsets.
@group(0) @binding(0) var<storage, read> src_buf: array<u32>;
@group(0) @binding(1) var<storage, read> ut_buf: array<u32>;
@group(0) @binding(2) var<storage, read> file_start_buf: array<u32>;
@group(0) @binding(3) var<storage, read> slot_lo_buf: array<u32>;
@group(0) @binding(4) var<storage, read_write> slot_s_buf: array<u32>;
@group(0) @binding(5) var<storage, read_write> slot_ce_buf: array<u32>;
@group(0) @binding(6) var<storage, read_write> slot_cnt_buf: array<u32>;
@group(0) @binding(7) var<storage, read_write> p1_exit_buf: array<u32>;
@group(0) @binding(8) var<storage, read_write> entry_buf: array<u32>;
@group(0) @binding(9) var<storage, read_write> bad_buf: array<atomic<u32>>;
@group(0) @binding(10) var<storage, read_write> t_kind_buf: array<atomic<u32>>;
@group(0) @binding(11) var<storage, read_write> t_flags_buf: array<atomic<u32>>;
@group(0) @binding(12) var<storage, read_write> t_lo_buf: array<u32>;
@group(0) @binding(13) var<storage, read_write> t_hi_buf: array<u32>;
@group(0) @binding(14) var<storage, read_write> t_aux_buf: array<u32>;
@group(0) @binding(15) var<storage, read> params_buf: array<u32>;
@group(0) @binding(16) var<storage, read> mode_buf: array<u32>;
@group(0) @binding(17) var<storage, read_write> status_buf: array<atomic<u32>>;
@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;

// Per-thread GPU safety caps (docs/GPU-SAFETY.md), matching shaders/lex_kernels.metal.
const NONE: u32 = 0xFFFFFFFFu;
const MAX_CHUNK_BYTES: u32 = 65536u;
const MAX_PROLOGUE_BYTES: u32 = 16384u;
const MAX_SKIP_SLOTS: u32 = 4096u;
const MAX_CHAIN_BYTES: u32 = 65536u;
const MAX_CHAIN_STEPS: u32 = 8192u;
const LEX_STARTS: u32 = 0u;
const LEX_COUNT: u32 = 1u;
const LEX_CHAIN: u32 = 2u;
const LEX_EMIT: u32 = 3u;

const ST_DONE: u32 = 0u;
const ST_UNTERM: u32 = 1u;
const ST_CROSS: u32 = 2u;
const CLS_CLEAN: u32 = 0u;
const CLS_STR: u32 = 1u;
const CLS_BLOCK: u32 = 2u;
const CLS_RAW: u32 = 3u;
const CLS_CHAR: u32 = 4u;
const K_SKIP: u32 = 250u;
const K_CROSS: u32 = 251u;

// Unicode class table layout (see build.rs): u16 index[0x110000 >> 6], then 64-byte blocks.
const UT_BLOCKS: u32 = (0x110000u >> 6u) * 2u;

fn src_byte(i: u32) -> u32 {
    let at = wgpu_off[0u] + i;
    return (src_buf[at >> 2u] >> ((at & 3u) * 8u)) & 0xFFu;
}

fn ut_byte(i: u32) -> u32 {
    let at = wgpu_off[1u] + i;
    return (ut_buf[at >> 2u] >> ((at & 3u) * 8u)) & 0xFFu;
}

// The kind and flags columns are u8 buffers; each token index is written exactly once, so atomicOr into the
// enclosing word merges the byte lanes without a read-modify-write race between neighbouring tokens.
fn kind_set_byte(i: u32, v: u32) {
    let at = wgpu_off[10u] + i;
    atomicOr(&t_kind_buf[at >> 2u], (v & 0xFFu) << ((at & 3u) * 8u));
}

fn flags_set_byte(i: u32, v: u32) {
    let at = wgpu_off[11u] + i;
    atomicOr(&t_flags_buf[at >> 2u], (v & 0xFFu) << ((at & 3u) * 8u));
}
