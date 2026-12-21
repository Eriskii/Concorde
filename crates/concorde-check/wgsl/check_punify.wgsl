// WGSL port of concorde-check/shaders/check_punify.metal. Constants are prepended by `punify_metal.rs` from the
// same Rust constants as the generated Metal header.
//
// Every storage binding is declared as a flat array<u32> (or array<atomic<u32>>) and addressed through the
// binding-31 byte-offset table (`wgpu_off`): logical word k of binding N is at `(wgpu_off[N] >> 2) + k`. The shared
// WebGPU bridge binds the host's Metal buffer offsets there.

@group(0) @binding(0) var<storage, read> eb: array<u32>;                    // uint4 per type (4 words)
@group(0) @binding(1) var<storage, read> pb: array<u32>;                    // pool
@group(0) @binding(2) var<storage, read_write> ivar: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read> drains: array<u32>;                // PDrain (4 words)
@group(0) @binding(4) var<storage, read> ins: array<u32>;                   // PPair (4 words)
@group(0) @binding(5) var<storage, read> n_in: array<u32>;
@group(0) @binding(6) var<storage, read_write> outs: array<u32>;            // PPair (4 words)
@group(0) @binding(7) var<storage, read_write> ctl: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> deferred: array<u32>;        // uint4 (4 words)
@group(0) @binding(9) var<storage, read_write> bound: array<u32>;           // uint4 (4 words)
@group(0) @binding(10) var<storage, read_write> marks: array<u32>;
@group(0) @binding(11) var<storage, read> caps: array<u32>;                 // uint4
@group(0) @binding(12) var<storage, read_write> n_next: array<u32>;
@group(0) @binding(13) var<storage, read_write> args_buf: array<u32>;
@group(0) @binding(14) var<storage, read_write> stamp: array<atomic<u32>>;
@group(0) @binding(15) var<storage, read> caps2: array<u32>;                // uint4
@group(0) @binding(16) var<storage, read_write> undo: array<u32>;           // uint2 per entry (2 words)
@group(0) @binding(30) var<storage, read_write> pool: array<atomic<u32>>;
@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;

const P_DONE: u32 = 0u;
const P_LOOSE: u32 = 1u;
const P_MISMATCH: u32 = 2u;
const P_DEFER: u32 = 3u;
const P_AGAIN: u32 = 4u;
const P_FULL: u32 = 5u;

const PS_OUT: u32 = 1u;
const PS_DEFER: u32 = 2u;
const PS_BOUND: u32 = 4u;

const GPU_FUEL_CHUNK: u32 = 256u;

struct GpuFuel {
    left: u32,
    run: u32,
    chunk: u32,
    cmax: u32,
}

struct PSt {
    p: u32,
    t: u32,
    via: u32,
}

struct StepRes {
    r: u32,
    dp: u32,
    dt: u32,
    bv: u32,
}

// Per-invocation state of the unified pair (replaces the Metal `thread Px&`).
var<private> px_bad: bool;
var<private> px_n_types: u32;
var<private> px_pool_len: u32;
var<private> px_n_vars: u32;
var<private> px_round: u32;
var<private> px_var_off: u32;
var<private> px_body: u32;
var<private> px_undo_cap: u32;
var<private> px_f: GpuFuel;
var<private> st: array<PSt, P_STACK>;
var<private> st_n: u32;

fn fuel_begin(pool_cap: u32, free_steps: u32, chunk: u32) -> GpuFuel {
    let run = min(pool_cap, free_steps);
    return GpuFuel(pool_cap - run, run, 1u, max(chunk, 1u));
}

fn fuel_drain() {
    atomicStore(&pool[wgpu_off[30] >> 2u], 0u);
    px_f.left = 0u;
    px_f.run = 0u;
}

fn fuel_refill() -> bool {
    let c = min(px_f.left, px_f.chunk);
    if (c == 0u) {
        fuel_drain();
        return false;
    }
    let idx = (wgpu_off[30] >> 2u);
    let old = atomicSub(&pool[idx], c);
    if (old < c || old >= 0x80000000u) {
        fuel_drain();
        return false;
    }
    px_f.left = px_f.left - c;
    px_f.run = c - 1u;
    px_f.chunk = min(px_f.chunk * 2u, px_f.cmax);
    return true;
}

fn fuel_take() -> bool {
    if (px_f.run != 0u) {
        px_f.run = px_f.run - 1u;
        return true;
    }
    return fuel_refill();
}

fn ptake() -> bool {
    return fuel_take();
}

fn pent(t: u32) -> vec4<u32> {
    if (t == UNSET || t == 0u || (t & CONST_TAG) != 0u) {
        return vec4<u32>(0u, 0u, 0u, 0u);
    }
    if (t < px_n_types) {
        let i = (wgpu_off[0] >> 2u) + t * 4u;
        return vec4<u32>(eb[i], eb[i + 1u], eb[i + 2u], eb[i + 3u]);
    }
    px_bad = true;
    return vec4<u32>(0u, 0u, 0u, 0u);
}

fn ppool(i: u32) -> u32 {
    if (i < px_pool_len) {
        return pb[(wgpu_off[1] >> 2u) + i];
    }
    px_bad = true;
    return 0u;
}

fn plen(id: u32) -> u32 {
    if (id == 0u) {
        return 0u;
    }
    return ppool(id - 1u);
}

fn pelem(id: u32, i: u32) -> u32 {
    return ppool(id + i);
}

fn pvar_load(v: u32) -> u32 {
    if (v >= px_n_vars) {
        px_bad = true;
        return UNSET;
    }
    let idx = (wgpu_off[2] >> 2u) + px_var_off + v;
    return atomicLoad(&ivar[idx]);
}

fn pcas(v: u32, t: u32) -> bool {
    if (v >= px_n_vars) {
        px_bad = true;
        return false;
    }
    let idx = (wgpu_off[2] >> 2u) + px_var_off + v;
    let res = atomicCompareExchangeWeak(&ivar[idx], UNSET, t);
    if (!res.exchanged) {
        return false;
    }
    let sidx = (wgpu_off[14] >> 2u) + px_var_off + v;
    atomicStore(&stamp[sidx], px_round);
    let k = atomicAdd(&ctl[(wgpu_off[7] >> 2u) + 4u], 1u);
    if (k < px_undo_cap) {
        let ui = (wgpu_off[16] >> 2u) + k * 2u;
        undo[ui] = px_var_off + v;
        undo[ui + 1u] = px_body;
    } else {
        atomicOr(&ctl[(wgpu_off[7] >> 2u) + 0u], PS_OUT);
    }
    return true;
}

fn pnkids(t: u32) -> u32 {
    let e = pent(t);
    if (e.x == TK_TUPLE) {
        return plen(e.y);
    }
    if (e.x == TK_ARRAY) {
        return 2u;
    }
    if (e.x == TK_SLICE || e.x == TK_PTR_CONST || e.x == TK_PTR_MUT || e.x == TK_REF || e.x == TK_REF_MUT) {
        return 1u;
    }
    if (e.x == TK_FN_DEF || e.x == TK_CLOSURE || e.x == TK_ADT || e.x == TK_ALIAS_PROJ || e.x == TK_ALIAS_OPAQUE || e.x == TK_ALIAS_INHERENT || e.x == TK_ALIAS_FREE) {
        if (e.z != 0u && e.z != UNSET) {
            return plen(e.z);
        }
        return 0u;
    }
    if (e.x == TK_FN_PTR) {
        let n = plen(e.y);
        if (n > 0u) {
            return n - 1u;
        }
        return 0u;
    }
    if (e.x == TK_DYN) {
        let p = 2u + pelem(e.y, 1u);
        let nargs = pelem(e.y, p);
        return nargs + pelem(e.y, p + 1u + nargs);
    }
    return 0u;
}

fn pkid(t: u32, j: u32) -> u32 {
    let e = pent(t);
    if (e.x == TK_TUPLE) {
        return pelem(e.y, j);
    }
    if (e.x == TK_ARRAY) {
        if (j == 0u) {
            return e.y;
        }
        return CONST_TAG | e.z;
    }
    if (e.x == TK_SLICE || e.x == TK_PTR_CONST || e.x == TK_PTR_MUT || e.x == TK_REF || e.x == TK_REF_MUT) {
        return e.y;
    }
    if (e.x == TK_FN_PTR) {
        return pelem(e.y, 1u + j);
    }
    if (e.x == TK_DYN) {
        let p = 2u + pelem(e.y, 1u);
        let nargs = pelem(e.y, p);
        if (j < nargs) {
            return pelem(e.y, p + 1u + j);
        }
        return pelem(e.y, p + 1u + nargs + 1u + 2u * (j - nargs) + 1u);
    }
    return pelem(e.z, j);
}

fn pfind(t: u32) -> u32 {
    var y = t;
    loop {
        let e = pent(y);
        if (e.x != TK_INFER) {
            break;
        }
        let b = pvar_load(e.y);
        if (b == UNSET) {
            break;
        }
        if (!ptake()) {
            return UNSET;
        }
        y = b;
    }
    return y;
}

fn pconst_var(c: u32) -> u32 {
    let l = c & ~CONST_TAG;
    if (plen(l) >= 2u && pelem(l, 0u) == CK_INFER) {
        return pelem(l, 1u);
    }
    return UNSET;
}

fn pconst_head(c: u32) -> u32 {
    let l = c & ~CONST_TAG;
    if (plen(l) > 0u) {
        return pelem(l, 0u);
    }
    return UNSET;
}

fn pshallow_const(c_in: u32) -> u32 {
    var c = c_in;
    for (var i = 0u; i < P_CONST_CHAIN; i = i + 1u) {
        let v = pconst_var(c);
        if (v == UNSET || v >= px_n_vars) {
            break;
        }
        let b = pvar_load(v);
        if (b == UNSET) {
            break;
        }
        c = b;
    }
    return c;
}

fn pclass_ok(cls: u32, t: u32) -> bool {
    let k = pent(t).x;
    if (cls == 1u) {
        return k == TK_INT || k == TK_UINT || k == TK_INFER || k == TK_ERROR;
    }
    if (cls == 2u) {
        return k == TK_FLOAT || k == TK_INFER || k == TK_ERROR;
    }
    return true;
}

fn poccurs(v: u32, t: u32) -> bool {
    if ((pent(t).w & TF_HAS_INFER) == 0u) {
        return false;
    }
    var occ: array<u32, P_OCC>;
    var on = 0u;
    occ[0] = t;
    on = 1u;
    var n = 0u;
    loop {
        if (on == 0u) {
            break;
        }
        on = on - 1u;
        let y = occ[on];
        n = n + 1u;
        if (n > P_OCCURS_POPS || !ptake()) {
            return true;
        }
        if (y == UNSET || y == 0u || (y & CONST_TAG) != 0u) {
            continue;
        }
        if ((pent(y).w & TF_HAS_INFER) == 0u) {
            continue;
        }
        let e = pent(y);
        if (e.x == TK_INFER) {
            if (e.y == v) {
                return true;
            }
            let b = pvar_load(e.y);
            if (b != UNSET) {
                if (on == P_OCC) {
                    return true;
                }
                occ[on] = b;
                on = on + 1u;
            }
            continue;
        }
        let k = pnkids(y);
        if (on + k > P_OCC) {
            return true;
        }
        for (var j = 0u; j < k; j = j + 1u) {
            occ[on] = pkid(y, j);
            on = on + 1u;
        }
    }
    return false;
}

fn pkey_gt(ca: u32, va: u32, cb: u32, vb: u32) -> bool {
    let ha = select(0u, 1u, ca == 0u);
    let hb = select(0u, 1u, cb == 0u);
    if (ha != hb) {
        return ha > hb;
    }
    return va > vb;
}

fn pstep(p_in: u32, t_in: u32, via: u32) -> StepRes {
    var p = p_in;
    var t = t_in;
    var out = StepRes(P_DONE, 0u, 0u, UNSET);
    if (p == t) {
        return out;
    }
    if (p == UNSET || t == UNSET || p == 0u || t == 0u) {
        out.r = P_MISMATCH;
        return out;
    }
    if (((p ^ t) & CONST_TAG) != 0u) {
        var c = t;
        var other = p;
        if ((p & CONST_TAG) != 0u) {
            c = p;
            other = t;
        }
        let h = pconst_head(c);
        var loose = false;
        if (h == UNSET || h == CK_ERROR || h == CK_INFER) {
            loose = true;
        } else if (pent(other).x == TK_ERROR) {
            loose = true;
        }
        out.r = select(P_MISMATCH, P_LOOSE, loose);
        return out;
    }
    if ((p & CONST_TAG) != 0u) {
        p = pshallow_const(p);
        t = pshallow_const(t);
        if (p == t) {
            return out;
        }
        let vp = pconst_var(p);
        let vt = pconst_var(t);
        let hp = pconst_head(p);
        let ht = pconst_head(t);
        let ep = hp == UNSET || hp == CK_ERROR;
        let et = ht == UNSET || ht == CK_ERROR;
        if (vp != UNSET && !et) {
            out.r = select(P_AGAIN, P_DONE, pcas(vp, t));
            return out;
        }
        if (vt != UNSET && !ep) {
            out.r = select(P_AGAIN, P_DONE, pcas(vt, p));
            return out;
        }
        if (vp != UNSET || vt != UNSET) {
            out.r = P_LOOSE;
            return out;
        }
        if (hp == UNSET || ht == UNSET) {
            out.r = P_LOOSE;
            return out;
        }
        if (hp == CK_ERROR || ht == CK_ERROR || hp == CK_UNEVAL || ht == CK_UNEVAL) {
            out.r = P_LOOSE;
            return out;
        }
        let pl = p & ~CONST_TAG;
        let tl = t & ~CONST_TAG;
        let same = hp == CK_PARAM && ht == CK_PARAM && plen(pl) >= 2u && plen(tl) >= 2u && pelem(pl, 1u) == pelem(tl, 1u);
        out.r = select(P_MISMATCH, P_LOOSE, same);
        return out;
    }
    p = pfind(p);
    t = pfind(t);
    if (p == UNSET || t == UNSET) {
        out.r = P_AGAIN;
        return out;
    }
    if (p == t) {
        return out;
    }
    let pe = pent(p);
    let te = pent(t);
    let pi = pe.x == TK_INFER;
    let ti = te.x == TK_INFER;
    if (pi && ti) {
        let cp = pe.z;
        let ct = te.z;
        if (cp != 0u && ct != 0u && cp != ct) {
            out.r = P_MISMATCH;
            return out;
        }
        let plose = pkey_gt(cp, pe.y, ct, te.y);
        var lose = te.y;
        var win = p;
        if (plose) {
            lose = pe.y;
            win = t;
        }
        out.r = select(P_AGAIN, P_DONE, pcas(lose, win));
        return out;
    }
    if (pi || ti) {
        var v = te;
        var other = p;
        if (pi) {
            v = pe;
            other = t;
        }
        if (!pclass_ok(v.z, other)) {
            out.r = P_MISMATCH;
            return out;
        }
        if (poccurs(v.y, other)) {
            out.r = P_MISMATCH;
            return out;
        }
        if (!pcas(v.y, other)) {
            out.r = P_AGAIN;
            return out;
        }
        if ((pent(other).w & TF_HAS_INFER) != 0u) {
            out.bv = v.y;
        }
        out.r = P_DONE;
        return out;
    }
    if (pe.x == TK_ALIAS_PROJ || te.x == TK_ALIAS_PROJ) {
        out.dp = p;
        out.dt = t;
        out.r = P_DEFER;
        return out;
    }
    if (pe.x != te.x) {
        out.r = P_MISMATCH;
        return out;
    }
    if (pe.x == TK_ERROR) {
        out.r = P_LOOSE;
        return out;
    }
    if (pe.x == TK_PARAM) {
        out.r = select(P_MISMATCH, P_LOOSE, pe.y == te.y);
        return out;
    }
    if (pe.x == TK_FOREIGN || pe.x == TK_INT || pe.x == TK_UINT || pe.x == TK_FLOAT || pe.x == TK_BOOL || pe.x == TK_CHAR || pe.x == TK_STR || pe.x == TK_NEVER) {
        out.r = P_MISMATCH;
        return out;
    }
    if (pe.x == TK_ADT || pe.x == TK_FN_DEF || pe.x == TK_CLOSURE || pe.x == TK_ALIAS_OPAQUE || pe.x == TK_ALIAS_INHERENT || pe.x == TK_ALIAS_FREE) {
        if (pe.y != te.y) {
            out.r = P_MISMATCH;
            return out;
        }
    }
    if (pe.x == TK_FN_PTR) {
        if (pelem(pe.y, 0u) != pelem(te.y, 0u)) {
            out.r = P_MISMATCH;
            return out;
        }
    }
    if (pe.x == TK_DYN) {
        let np = pelem(pe.y, 1u);
        let nt = pelem(te.y, 1u);
        if (pelem(pe.y, 0u) != pelem(te.y, 0u) || np != nt) {
            out.r = P_MISMATCH;
            return out;
        }
        if (np > P_STACK) {
            out.r = P_FULL;
            return out;
        }
        for (var i = 0u; i < np; i = i + 1u) {
            if (pelem(pe.y, 2u + i) != pelem(te.y, 2u + i)) {
                out.r = P_MISMATCH;
                return out;
            }
        }
        let ap = 2u + np;
        let nargs = pelem(pe.y, ap);
        if (nargs != pelem(te.y, ap)) {
            out.r = P_MISMATCH;
            return out;
        }
        let bp = ap + 1u + nargs;
        let nassoc = pelem(pe.y, bp);
        if (nassoc != pelem(te.y, bp)) {
            out.r = P_MISMATCH;
            return out;
        }
        if (nassoc > P_STACK) {
            out.r = P_FULL;
            return out;
        }
        for (var i = 0u; i < nassoc; i = i + 1u) {
            if (pelem(pe.y, bp + 1u + 2u * i) != pelem(te.y, bp + 1u + 2u * i)) {
                out.r = P_MISMATCH;
                return out;
            }
        }
    }
    let k = pnkids(p);
    if (k != pnkids(t)) {
        out.r = P_MISMATCH;
        return out;
    }
    if (st_n + k > P_STACK) {
        out.r = P_FULL;
        return out;
    }
    for (var i = k; i > 0u; i = i - 1u) {
        st[st_n].p = pkid(p, i - 1u);
        st[st_n].t = pkid(t, i - 1u);
        st[st_n].via = via;
        st_n = st_n + 1u;
    }
    out.r = P_DONE;
    return out;
}

@compute @workgroup_size(64)
fn chk_punify(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    if (tid >= n_in[wgpu_off[5] >> 2u]) {
        return;
    }
    let qi = (wgpu_off[4] >> 2u) + tid * 4u;
    let qa = ins[qi];
    let qb = ins[qi + 1u];
    let qtag = ins[qi + 2u];
    let qdrain = ins[qi + 3u];
    let di = (wgpu_off[3] >> 2u) + qdrain * 4u;
    let d_var_off = drains[di];
    let d_n_vars = drains[di + 1u];
    let body = qtag & 0x7FFFFFFFu;

    let ci = wgpu_off[11] >> 2u;
    let cap_out = caps[ci + 2u];
    let cap_dw = caps[ci + 3u];
    let c2i = wgpu_off[15] >> 2u;

    px_bad = false;
    px_n_types = caps[ci];
    px_pool_len = caps[ci + 1u];
    px_n_vars = d_n_vars;
    px_var_off = d_var_off;
    px_round = caps2[c2i];
    px_body = body;
    px_undo_cap = caps2[c2i + 1u];
    px_f = fuel_begin(P_FUEL, P_FREE, GPU_FUEL_CHUNK);

    st[0].p = qa;
    st[0].t = qb;
    st[0].via = qtag >> 31u;
    st_n = 1u;
    var mark = false;
    loop {
        if (st_n == 0u) {
            break;
        }
        if (!ptake()) {
            break;
        }
        st_n = st_n - 1u;
        let p = st[st_n].p;
        let t = st[st_n].t;
        var infer_flag = 0u;
        if (pent(p).x == TK_INFER) {
            infer_flag = 1u;
        } else if (pent(t).x == TK_INFER) {
            infer_flag = 1u;
        }
        let via = st[st_n].via | infer_flag;
        let res = pstep(p, t, via);
        if (px_bad) {
            mark = true;
            break;
        }
        if (res.r == P_LOOSE) {
            if (via != 0u) {
                mark = true;
            }
        } else if (res.r == P_MISMATCH) {
            mark = true;
        } else if (res.r == P_DEFER) {
            if (via != 0u) {
                mark = true;
            }
            let k = atomicAdd(&ctl[(wgpu_off[7] >> 2u) + 2u], 1u);
            if (k < cap_dw) {
                let fi = (wgpu_off[8] >> 2u) + k * 4u;
                deferred[fi] = res.dp;
                deferred[fi + 1u] = res.dt;
                deferred[fi + 2u] = body;
                deferred[fi + 3u] = qdrain;
            } else {
                atomicOr(&ctl[(wgpu_off[7] >> 2u) + 0u], PS_DEFER);
            }
        } else if (res.r == P_AGAIN || res.r == P_FULL) {
            st[st_n].p = p;
            st[st_n].t = t;
            st[st_n].via = via;
            st_n = st_n + 1u;
            if (res.r == P_FULL) {
                break;
            }
        }
        if (res.bv != UNSET) {
            let k = atomicAdd(&ctl[(wgpu_off[7] >> 2u) + 3u], 1u);
            if (k < cap_dw) {
                let bi = (wgpu_off[9] >> 2u) + k * 4u;
                bound[bi] = res.bv;
                bound[bi + 1u] = body;
                bound[bi + 2u] = qdrain;
                bound[bi + 3u] = 0u;
            } else {
                atomicOr(&ctl[(wgpu_off[7] >> 2u) + 0u], PS_BOUND);
            }
        }
    }
    for (var i = 0u; i < st_n; i = i + 1u) {
        let k = atomicAdd(&ctl[(wgpu_off[7] >> 2u) + 1u], 1u);
        if (k < cap_out) {
            let oi = (wgpu_off[6] >> 2u) + k * 4u;
            outs[oi] = st[i].p;
            outs[oi + 1u] = st[i].t;
            outs[oi + 2u] = body | (st[i].via << 31u);
            outs[oi + 3u] = qdrain;
        } else {
            atomicOr(&ctl[(wgpu_off[7] >> 2u) + 0u], PS_OUT);
            mark = true;
        }
    }
    if (mark && body != P_NO_BODY) {
        marks[(wgpu_off[10] >> 2u) + body] = 1u;
    }
}

@compute @workgroup_size(64)
fn chk_punify_cycles(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    let ci = wgpu_off[11] >> 2u;
    let ctl3 = atomicLoad(&ctl[(wgpu_off[7] >> 2u) + 3u]);
    if (tid >= min(ctl3, caps[ci + 3u])) {
        return;
    }
    let bi = (wgpu_off[9] >> 2u) + tid * 4u;
    let bx = bound[bi];
    let by = bound[bi + 1u];
    let bz = bound[bi + 2u];
    let di = (wgpu_off[3] >> 2u) + bz * 4u;

    px_bad = false;
    px_n_types = caps[ci];
    px_pool_len = caps[ci + 1u];
    px_n_vars = drains[di + 1u];
    px_var_off = drains[di];
    px_undo_cap = 0u;
    px_f = fuel_begin(P_FUEL, P_FREE, GPU_FUEL_CHUNK);

    let t = pvar_load(bx);
    if (by != P_NO_BODY) {
        var hit = false;
        if (t != UNSET) {
            let tx = pent(t).x;
            if (tx != TK_INFER) {
                if (poccurs(bx, t)) {
                    hit = true;
                }
            }
        }
        if (px_bad) {
            hit = true;
        }
        if (hit) {
            marks[(wgpu_off[10] >> 2u) + by] = 1u;
        }
    }
}

@compute @workgroup_size(1)
fn chk_punify_args(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x != 0u) {
        return;
    }
    let c7 = wgpu_off[7] >> 2u;
    let ci = wgpu_off[11] >> 2u;
    let n = min(atomicLoad(&ctl[c7 + 1u]), caps[ci + 2u]);
    n_next[wgpu_off[12] >> 2u] = n;
    let ai = wgpu_off[13] >> 2u;
    args_buf[ai] = (n + 63u) / 64u;
    args_buf[ai + 1u] = 1u;
    args_buf[ai + 2u] = 1u;
    atomicStore(&ctl[c7 + 1u], 0u);
}

@compute @workgroup_size(64)
fn chk_punify_restore(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    let c2 = wgpu_off[15] >> 2u;
    let lim = min(atomicLoad(&ctl[(wgpu_off[7] >> 2u) + 4u]), caps2[c2 + 1u]);
    if (tid >= lim) {
        return;
    }
    let ui = (wgpu_off[16] >> 2u) + tid * 2u;
    let ux = undo[ui];
    let uy = undo[ui + 1u];
    if (uy != P_NO_BODY && marks[(wgpu_off[10] >> 2u) + uy] != 0u) {
        let iv = (wgpu_off[2] >> 2u) + ux;
        atomicStore(&ivar[iv], UNSET);
    }
}
