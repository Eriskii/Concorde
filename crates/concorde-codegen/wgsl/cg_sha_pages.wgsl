// WGSL port of cg_sha_pages in shaders/cg_link.metal (SHA-256 over 4 KiB pages).

@group(0) @binding(0) var<storage, read_write> file: array<u32>;
@group(0) @binding(1) var<storage, read> L_buf: array<u32>;
@group(0) @binding(2) var<storage, read> base_page_buf: array<u32>;
@group(0) @binding(31) var<storage, read> wgpu_off: array<u32>;

const SHA_K: array<u32, 64> = array<u32, 64>(
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u);

fn l_u64(idx: u32) -> U64 {
    let b = (wgpu_off[1] >> 2u) + 2u * idx;
    return U64(L_buf[b], L_buf[b + 1u]);
}
fn file_word(idx: u32) -> u32 { return file[(wgpu_off[0] >> 2u) + idx]; }
fn file_set(idx: u32, v: u32) { file[(wgpu_off[0] >> 2u) + idx] = v; }
fn base_page() -> u32 { return base_page_buf[wgpu_off[2] >> 2u]; }
fn ror(x: u32, n: u32) -> u32 { return (x >> n) | (x << (32u - n)); }
fn bswap32(x: u32) -> u32 {
    return ((x << 24u) & 0xFF000000u) | ((x << 8u) & 0x00FF0000u) | ((x >> 8u) & 0x0000FF00u) | (x >> 24u);
}

struct ShaState {
    h: array<u32, 8>,
    w: array<u32, 16>,
}

fn sha_block(st: ptr<function, ShaState>) {
    var a = (*st).h[0];
    var b = (*st).h[1];
    var c = (*st).h[2];
    var d = (*st).h[3];
    var e = (*st).h[4];
    var f = (*st).h[5];
    var g = (*st).h[6];
    var hh = (*st).h[7];
    for (var grp = 0u; grp < 4u; grp = grp + 1u) {
        for (var j = 0u; j < 16u; j = j + 1u) {
            if (grp > 0u) {
                let w15 = (*st).w[(j + 1u) & 15u];
                let w2 = (*st).w[(j + 14u) & 15u];
                (*st).w[j] = (*st).w[j] + (ror(w15, 7u) ^ ror(w15, 18u) ^ (w15 >> 3u))
                    + (*st).w[(j + 9u) & 15u]
                    + (ror(w2, 17u) ^ ror(w2, 19u) ^ (w2 >> 10u));
            }
            let t1 = hh + (ror(e, 6u) ^ ror(e, 11u) ^ ror(e, 25u)) + (g ^ (e & (f ^ g)))
                + SHA_K[grp * 16u + j] + (*st).w[j];
            let t2 = (ror(a, 2u) ^ ror(a, 13u) ^ ror(a, 22u)) + ((a & b) | (c & (a | b)));
            hh = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
    }
    (*st).h[0] = (*st).h[0] + a;
    (*st).h[1] = (*st).h[1] + b;
    (*st).h[2] = (*st).h[2] + c;
    (*st).h[3] = (*st).h[3] + d;
    (*st).h[4] = (*st).h[4] + e;
    (*st).h[5] = (*st).h[5] + f;
    (*st).h[6] = (*st).h[6] + g;
    (*st).h[7] = (*st).h[7] + hh;
}

@compute @workgroup_size(256)
fn cg_sha_pages(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let gid = base_page() + gid3.x;
    if (!u64_lt(u64_from32(gid), l_u64(LF_NSLOTS))) { return; }
    let code_limit = l_u64(LF_SIG_OFF);
    let start = u64_shl(u64_from32(gid), 12u);
    var end = u64_add32(start, 4096u);
    if (u64_lt(code_limit, end)) { end = code_limit; }
    let len = u64_sub(end, start).lo;
    let base_word = u64_shr(start, 2u).lo;
    var st: ShaState;
    st.h = array<u32, 8>(0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                         0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u);
    for (var j = 0u; j < 16u; j = j + 1u) { st.w[j] = 0u; }
    let full = len >> 6u;
    for (var blk = 0u; blk < full; blk = blk + 1u) {
        for (var j = 0u; j < 4u; j = j + 1u) {
            let vbase = base_word + blk * 16u + 4u * j;
            st.w[4u * j + 0u] = bswap32(file_word(vbase));
            st.w[4u * j + 1u] = bswap32(file_word(vbase + 1u));
            st.w[4u * j + 2u] = bswap32(file_word(vbase + 2u));
            st.w[4u * j + 3u] = bswap32(file_word(vbase + 3u));
        }
        sha_block(&st);
    }
    let rem_words = (len & 63u) >> 2u;
    for (var j = 0u; j < 16u; j = j + 1u) {
        if (j < rem_words) {
            st.w[j] = bswap32(file_word(base_word + full * 16u + j));
        } else {
            st.w[j] = 0u;
        }
    }
    st.w[rem_words] = 0x80000000u;
    if (rem_words >= 14u) {
        sha_block(&st);
        for (var j = 0u; j < 16u; j = j + 1u) { st.w[j] = 0u; }
    }
    st.w[14] = 0u;
    st.w[15] = len * 8u;
    sha_block(&st);

    let sig = l_u64(LF_SIG_OFF);
    let hash_off = l_u64(LF_HASH_OFF);
    let dest64 = u64_shr(u64_add(u64_add32(sig, 20u), u64_add(hash_off, u64_shl(u64_from32(gid), 5u))), 2u);
    let dest = dest64.lo;
    for (var j = 0u; j < 8u; j = j + 1u) {
        file_set(dest + j, bswap32(st.h[j]));
    }
}
