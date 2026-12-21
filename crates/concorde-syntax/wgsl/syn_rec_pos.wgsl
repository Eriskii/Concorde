// WGSL port of arena.metal `syn_rec_pos` (with the shared Metal fuel semantics inline).

@group(0) @binding(0) var<storage, read> p_head_b: array<u32>;
@group(0) @binding(1) var<storage, read> p_pref_b: array<u32>;
@group(0) @binding(2) var<storage, read> p_tok_b: array<u32>;
@group(0) @binding(3) var<storage, read> S_b: array<u32>;
@group(0) @binding(4) var<storage, read_write> p_at_b: array<u32>;
@group(0) @binding(5) var<storage, read_write> ctl: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read> pcap_b: array<u32>;
@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;

const CTL_SLOT: u32 = 5u;

fn ctl_pos(k: u32) -> u32 {
    return (wgpu_off[CTL_SLOT] >> 2u) + k;
}

struct GpuFuel {
    left: u32,
    run: u32,
    chunk: u32,
    cmax: u32,
}

fn fuel_begin_chunk(cap: u32, free_steps: u32, chunk: u32) -> GpuFuel {
    let run = min(cap, free_steps);
    return GpuFuel(cap - run, run, 1u, max(chunk, 1u));
}

fn fuel_drain(f: ptr<function, GpuFuel>) {
    atomicStore(&ctl[ctl_pos(CTL_POOL)], 0u);
    (*f).left = 0u;
    (*f).run = 0u;
}

fn fuel_refill(f: ptr<function, GpuFuel>) -> bool {
    let c = min((*f).left, (*f).chunk);
    if (c == 0u) {
        fuel_drain(f);
        return false;
    }
    let old = atomicSub(&ctl[ctl_pos(CTL_POOL)], c);
    if (old < c || old >= 0x80000000u) {
        fuel_drain(f);
        return false;
    }
    (*f).left = (*f).left - c;
    (*f).run = c - 1u;
    (*f).chunk = min((*f).chunk * 2u, (*f).cmax);
    return true;
}

fn fuel_take(f: ptr<function, GpuFuel>) -> bool {
    if ((*f).run != 0u) {
        (*f).run = (*f).run - 1u;
        return true;
    }
    return fuel_refill(f);
}

@compute @workgroup_size(256)
fn syn_rec_pos(@builtin(global_invocation_id) gid: vec3<u32>) {
    let r = gid.x;
    let pool_cap = pcap_b[wgpu_off[6] >> 2u];
    let co = wgpu_off[5] >> 2u;
    let used = min(atomicLoad(&ctl[co + CTL_CHUNK]) * CHUNK, pool_cap);
    if (r >= used) { return; }
    if (p_head_b[(wgpu_off[0] >> 2u) + r] == 0u) {
        p_at_b[(wgpu_off[4] >> 2u) + r] = NONE;
        return;
    }
    let t = p_tok_b[(wgpu_off[2] >> 2u) + r];
    var j = 0u;
    var gf = fuel_begin_chunk(min(used, REC_WALK_MAX), WALK_FREE, WALK_CHUNK);
    var q = p_pref_b[(wgpu_off[1] >> 2u) + r];
    loop {
        if (q == NONE) { break; }
        if (p_tok_b[(wgpu_off[2] >> 2u) + q] != t) { break; }
        if (!fuel_take(&gf)) {
            atomicAdd(&ctl[co + CTL_FUEL], 1u);
            break;
        }
        j = j + 1u;
        q = p_pref_b[(wgpu_off[1] >> 2u) + q];
    }
    if (j > 2u) {
        atomicMax(&ctl[co + CTL_CHAIN], j);
    }
    p_at_b[(wgpu_off[4] >> 2u) + r] = S_b[(wgpu_off[3] >> 2u) + t] + j;
}
