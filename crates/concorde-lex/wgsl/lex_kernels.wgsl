// Kernels of the chunked lexer. Port of shaders/lex_kernels.metal.

struct BadHit {
    pos: u32,
    steps: u32,
}

fn p1_exit_get(k: u32) -> vec4<u32> {
    let b = (wgpu_off[7u] >> 2u) + k * 4u;
    return vec4<u32>(p1_exit_buf[b], p1_exit_buf[b + 1u], p1_exit_buf[b + 2u], p1_exit_buf[b + 3u]);
}

fn p1_exit_set(k: u32, v: vec4<u32>) {
    let b = (wgpu_off[7u] >> 2u) + k * 4u;
    p1_exit_buf[b] = v.x;
    p1_exit_buf[b + 1u] = v.y;
    p1_exit_buf[b + 2u] = v.z;
    p1_exit_buf[b + 3u] = v.w;
}

fn entry_get(k: u32) -> vec4<u32> {
    let b = (wgpu_off[8u] >> 2u) + k * 4u;
    return vec4<u32>(entry_buf[b], entry_buf[b + 1u], entry_buf[b + 2u], entry_buf[b + 3u]);
}

fn entry_set(k: u32, v: vec4<u32>) {
    let b = (wgpu_off[8u] >> 2u) + k * 4u;
    entry_buf[b] = v.x;
    entry_buf[b + 1u] = v.y;
    entry_buf[b + 2u] = v.z;
    entry_buf[b + 3u] = v.w;
}

fn file_of_slot(n_files: u32, slot: u32) -> u32 {
    var lo = 0u;
    var hi = n_files;
    while (lo + 1u < hi) {
        let mid = (lo + hi) >> 1u;
        if (slot_lo_buf[(wgpu_off[3u] >> 2u) + mid] <= slot) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

fn next_start(start: u32, last: u32, fallback: u32) -> u32 {
    let lim = min(last, start + MAX_SKIP_SLOTS);
    var k = start;
    while (k < lim) {
        let v = slot_s_buf[(wgpu_off[4u] >> 2u) + k];
        if (v != NONE) {
            return v;
        }
        k = k + 1u;
    }
    if (lim < last) {
        return NONE;
    }
    return fallback;
}

fn next_bad(k_in: u32, last: u32, steps_in: u32) -> BadHit {
    var k = k_in;
    var steps = steps_in;
    while (k < last) {
        steps = steps + 1u;
        if (steps > MAX_CHAIN_STEPS) {
            return BadHit(last, steps);
        }
        let w = atomicLoad(&bad_buf[(wgpu_off[9u] >> 2u) + (k >> 5u)]) >> (k & 31u);
        if (w != 0u) {
            return BadHit(min(k + countTrailingZeros(w), last), steps);
        }
        k = (k | 31u) + 1u;
    }
    return BadHit(last, steps);
}

@compute @workgroup_size(32)
fn lex_main(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let gid = gid3.x;
    let pb = wgpu_off[15u] >> 2u;
    let n_files = params_buf[pb + 0u];
    let n_slots = params_buf[pb + 1u];
    let k_bytes = params_buf[pb + 2u];
    let tok_cap = params_buf[pb + 4u];
    let mode = mode_buf[wgpu_off[16u] >> 2u];
    let per_file = mode == LEX_CHAIN;
    var bound = n_slots;
    if (per_file) {
        bound = n_files;
    }
    if (gid >= bound) {
        return;
    }
    let sb = wgpu_off[17u] >> 2u;
    if (mode != LEX_STARTS) {
        if ((atomicLoad(&status_buf[sb]) & LEX_STATUS_FUEL) != 0u) {
            return;
        }
    }
    var f = gid;
    if (!per_file) {
        f = file_of_slot(n_files, gid);
    }
    let a = file_start_buf[(wgpu_off[2u] >> 2u) + f];
    let b = file_start_buf[(wgpu_off[2u] >> 2u) + f + 1u];
    var first = gid;
    var last = gid + 1u;
    if (per_file) {
        first = slot_lo_buf[(wgpu_off[3u] >> 2u) + f];
        last = slot_lo_buf[(wgpu_off[3u] >> 2u) + f + 1u];
    }

    if (mode == LEX_STARTS) {
        let j = gid - slot_lo_buf[(wgpu_off[3u] >> 2u) + f];
        var r = a;
        if (j != 0u) {
            let wlo = a + j * k_bytes;
            let whi = min(wlo + k_bytes, b);
            r = NONE;
            var q = whi;
            while (q > wlo) {
                if (src_byte(q - 1u) == 0x0Au) {
                    if (q < b) {
                        r = q;
                    } else {
                        r = NONE;
                    }
                    break;
                }
                q = q - 1u;
            }
        }
        slot_s_buf[(wgpu_off[4u] >> 2u) + gid] = r;
        return;
    }

    var chain_bytes = 0u;
    var chain_steps = 0u;
    var st = vec4<u32>(0u, 0u, 0u, 0u);
    if (mode == LEX_EMIT) {
        st = entry_get(first);
    }
    var k = first;
    while (k < last) {
        if (per_file && ((st.x & 0xFFu) == CLS_CLEAN)) {
            let hit = next_bad(k, last, chain_steps);
            chain_steps = hit.steps;
            if (chain_steps > MAX_CHAIN_STEPS) {
                atomicOr(&status_buf[sb], LEX_STATUS_FUEL);
                break;
            }
            if (hit.pos >= last) {
                break;
            }
            st = p1_exit_get(hit.pos);
            k = hit.pos + 1u;
            continue;
        }
        if (per_file) {
            chain_steps = chain_steps + 1u;
            if (chain_steps > MAX_CHAIN_STEPS) {
                atomicOr(&status_buf[sb], LEX_STATUS_FUEL);
                break;
            }
        }
        var s0 = slot_s_buf[(wgpu_off[4u] >> 2u) + k];
        if (s0 == NONE) {
            if (mode == LEX_COUNT) {
                slot_ce_buf[(wgpu_off[5u] >> 2u) + k] = NONE;
                slot_cnt_buf[(wgpu_off[6u] >> 2u) + k] = 0u;
                p1_exit_set(k, vec4<u32>(0u, 0u, 0u, 0u));
                entry_set(k, vec4<u32>(0u, 0u, 0u, 0u));
            }
            k = k + 1u;
            continue;
        }
        var ce = 0u;
        if (mode == LEX_COUNT) {
            ce = next_start(k + 1u, slot_lo_buf[(wgpu_off[3u] >> 2u) + f + 1u], b);
            if (ce == NONE) {
                slot_ce_buf[(wgpu_off[5u] >> 2u) + k] = NONE;
                slot_cnt_buf[(wgpu_off[6u] >> 2u) + k] = 0u;
                p1_exit_set(k, vec4<u32>(0u, 0u, 0u, 0u));
                entry_set(k, vec4<u32>(0u, 0u, 0u, 0u));
                atomicOr(&status_buf[sb], LEX_STATUS_FUEL);
                return;
            }
        } else {
            ce = slot_ce_buf[(wgpu_off[5u] >> 2u) + k];
        }
        if (mode != LEX_CHAIN && k == slot_lo_buf[(wgpu_off[3u] >> 2u) + f]) {
            let pro = file_prologue(a, b, min(b, a + MAX_PROLOGUE_BYTES));
            s0 = pro.p;
            if (pro.fuel) {
                if (mode == LEX_COUNT) {
                    slot_ce_buf[(wgpu_off[5u] >> 2u) + k] = NONE;
                    slot_cnt_buf[(wgpu_off[6u] >> 2u) + k] = 0u;
                    p1_exit_set(k, vec4<u32>(0u, 0u, 0u, 0u));
                    entry_set(k, vec4<u32>(0u, 0u, 0u, 0u));
                }
                atomicOr(&status_buf[sb], LEX_STATUS_FUEL);
                return;
            }
        }
        var span = 0u;
        if (ce > s0) {
            span = ce - s0;
        }
        if (span > MAX_CHUNK_BYTES) {
            if (mode == LEX_COUNT) {
                slot_ce_buf[(wgpu_off[5u] >> 2u) + k] = ce;
                slot_cnt_buf[(wgpu_off[6u] >> 2u) + k] = 0u;
                p1_exit_set(k, vec4<u32>(0u, 0u, 0u, 0u));
                entry_set(k, vec4<u32>(0u, 0u, 0u, 0u));
            }
            atomicOr(&status_buf[sb], LEX_STATUS_FUEL);
            return;
        }
        if (per_file) {
            chain_bytes = chain_bytes + span;
            if (chain_bytes > MAX_CHAIN_BYTES) {
                atomicOr(&status_buf[sb], LEX_STATUS_FUEL);
                break;
            }
        }
        let on = mode == LEX_EMIT;
        var base = 0u;
        if (on) {
            base = slot_cnt_buf[(wgpu_off[6u] >> 2u) + k];
        }
        let rr = lex_range(st, s0, b, ce, base, tok_cap, on);
        if (mode == LEX_COUNT) {
            slot_ce_buf[(wgpu_off[5u] >> 2u) + k] = ce;
            slot_cnt_buf[(wgpu_off[6u] >> 2u) + k] = rr.count;
            p1_exit_set(k, rr.exit);
            entry_set(k, vec4<u32>(0u, 0u, 0u, 0u));
            if ((rr.exit.x & 0xFFu) != CLS_CLEAN) {
                atomicOr(&bad_buf[(wgpu_off[9u] >> 2u) + (k >> 5u)], 1u << (k & 31u));
            }
        } else if (mode == LEX_CHAIN) {
            entry_set(k, st);
            slot_cnt_buf[(wgpu_off[6u] >> 2u) + k] = rr.count;
            st = rr.exit;
        }
        k = k + 1u;
    }
}
