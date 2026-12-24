// In-place exclusive scan of data[0 .. ceil(nbuf[0] / div)) by a single threadgroup of 1024 threads; the sum of
// all elements goes to total[0]. Port of lex_scan_tg in shaders/lex_misc.metal using workgroup-memory scans.

@group(0) @binding(0) var<storage, read_write> data_buf: array<u32>;
@group(0) @binding(1) var<storage, read> nbuf_buf: array<u32>;
@group(0) @binding(2) var<storage, read> div_buf: array<u32>;
@group(0) @binding(3) var<storage, read_write> total_buf: array<u32>;
@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;

const TG_SIZE: u32 = 1024u;

var<workgroup> scan_buf: array<u32, 1024>;

@compute @workgroup_size(1024)
fn lex_scan_tg(@builtin(local_invocation_index) lid: u32) {
    let nraw = nbuf_buf[wgpu_off[1u] >> 2u];
    let div = div_buf[wgpu_off[2u] >> 2u];
    let n = (nraw + div - 1u) / div;
    let db = wgpu_off[0u] >> 2u;
    var carry = 0u;
    var base = 0u;
    while (base < n) {
        let i = base + lid;
        var v = 0u;
        if (i < n) {
            v = data_buf[db + i];
        }
        scan_buf[lid] = v;
        workgroupBarrier();
        var offset = 1u;
        while (offset < TG_SIZE) {
            var t = scan_buf[lid];
            if (lid >= offset) {
                t = t + scan_buf[lid - offset];
            }
            workgroupBarrier();
            scan_buf[lid] = t;
            workgroupBarrier();
            offset = offset * 2u;
        }
        let inclusive = scan_buf[lid];
        let exclusive = inclusive - v;
        if (i < n) {
            data_buf[db + i] = carry + exclusive;
        }
        let block_total = scan_buf[TG_SIZE - 1u];
        carry = carry + block_total;
        workgroupBarrier();
        base = base + TG_SIZE;
    }
    if (lid == 0u) {
        total_buf[wgpu_off[3u] >> 2u] = carry;
    }
}
