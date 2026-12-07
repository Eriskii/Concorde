#![allow(unused)]

// Real FIPS 180-4 SHA-256 implemented in pure Rust, verified against NIST vectors.

fn rotr32(x: u32, n: u32) -> u32 {
    let v = (x as i64) & 0xFFFF_FFFF;
    let r = ((v >> (n as i64)) | ((v << ((32 - n) as i64)) & 0xFFFF_FFFF)) & 0xFFFF_FFFF;
    r as u32
}

fn add32(a: u32, b: u32) -> u32 {
    (((a as i64) + (b as i64)) & 0xFFFF_FFFF) as u32
}

fn fill_k(k: &mut [u32]) {
    k[0] = 0x428a2f98;
    k[1] = 0x71374491;
    k[2] = 0xb5c0fbcf;
    k[3] = 0xe9b5dba5;
    k[4] = 0x3956c25b;
    k[5] = 0x59f111f1;
    k[6] = 0x923f82a4;
    k[7] = 0xab1c5ed5;
    k[8] = 0xd807aa98;
    k[9] = 0x12835b01;
    k[10] = 0x243185be;
    k[11] = 0x550c7dc3;
    k[12] = 0x72be5d74;
    k[13] = 0x80deb1fe;
    k[14] = 0x9bdc06a7;
    k[15] = 0xc19bf174;
    k[16] = 0xe49b69c1;
    k[17] = 0xefbe4786;
    k[18] = 0x0fc19dc6;
    k[19] = 0x240ca1cc;
    k[20] = 0x2de92c6f;
    k[21] = 0x4a7484aa;
    k[22] = 0x5cb0a9dc;
    k[23] = 0x76f988da;
    k[24] = 0x983e5152;
    k[25] = 0xa831c66d;
    k[26] = 0xb00327c8;
    k[27] = 0xbf597fc7;
    k[28] = 0xc6e00bf3;
    k[29] = 0xd5a79147;
    k[30] = 0x06ca6351;
    k[31] = 0x14292967;
    k[32] = 0x27b70a85;
    k[33] = 0x2e1b2138;
    k[34] = 0x4d2c6dfc;
    k[35] = 0x53380d13;
    k[36] = 0x650a7354;
    k[37] = 0x766a0abb;
    k[38] = 0x81c2c92e;
    k[39] = 0x92722c85;
    k[40] = 0xa2bfe8a1;
    k[41] = 0xa81a664b;
    k[42] = 0xc24b8b70;
    k[43] = 0xc76c51a3;
    k[44] = 0xd192e819;
    k[45] = 0xd6990624;
    k[46] = 0xf40e3585;
    k[47] = 0x106aa070;
    k[48] = 0x19a4c116;
    k[49] = 0x1e376c08;
    k[50] = 0x2748774c;
    k[51] = 0x34b0bcb5;
    k[52] = 0x391c0cb3;
    k[53] = 0x4ed8aa4a;
    k[54] = 0x5b9cca4f;
    k[55] = 0x682e6ff3;
    k[56] = 0x748f82ee;
    k[57] = 0x78a5636f;
    k[58] = 0x84c87814;
    k[59] = 0x8cc70208;
    k[60] = 0x90befffa;
    k[61] = 0xa4506ceb;
    k[62] = 0xbef9a3f7;
    k[63] = 0xc67178f2;
}

fn sha256_compress(state: &mut [u32], block: &[u8], k: &[u32]) {
    let mut w: [u32; 64] = [0; 64];
    let mut i: usize = 0;
    while i < 16 {
        let b0 = block[i * 4] as u32;
        let b1 = block[i * 4 + 1] as u32;
        let b2 = block[i * 4 + 2] as u32;
        let b3 = block[i * 4 + 3] as u32;
        w[i] = (b0 << 24) | (b1 << 16) | (b2 << 8) | b3;
        i += 1;
    }
    while i < 64 {
        let s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        let s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = add32(add32(w[i - 16], s0), add32(w[i - 7], s1));
        i += 1;
    }

    let mut a = state[0];
    let mut b = state[1];
    let mut c = state[2];
    let mut d = state[3];
    let mut e = state[4];
    let mut f = state[5];
    let mut g = state[6];
    let mut h = state[7];

    let mut r: usize = 0;
    while r < 64 {
        let s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        let ch = (e & f) ^ (((!e) & 0xFFFF_FFFF) & g);
        let t1 = add32(add32(add32(h, s1), ch), add32(k[r], w[r]));
        let s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t2 = add32(s0, maj);

        h = g;
        g = f;
        f = e;
        e = add32(d, t1);
        d = c;
        c = b;
        b = a;
        a = add32(t1, t2);
        r += 1;
    }

    state[0] = add32(state[0], a);
    state[1] = add32(state[1], b);
    state[2] = add32(state[2], c);
    state[3] = add32(state[3], d);
    state[4] = add32(state[4], e);
    state[5] = add32(state[5], f);
    state[6] = add32(state[6], g);
    state[7] = add32(state[7], h);
}

fn sha256_short(msg: &str, out_words: &mut [u32]) {
    let mut k: [u32; 64] = [0; 64];
    fill_k(&mut k);

    out_words[0] = 0x6a09e667;
    out_words[1] = 0xbb67ae85;
    out_words[2] = 0x3c6ef372;
    out_words[3] = 0xa54ff53a;
    out_words[4] = 0x510e527f;
    out_words[5] = 0x9b05688c;
    out_words[6] = 0x1f83d9ab;
    out_words[7] = 0x5be0cd19;

    let bytes = msg.as_bytes();
    let len = bytes.len();
    let mut block: [u8; 64] = [0; 64];
    let mut i: usize = 0;
    while i < len {
        block[i] = bytes[i];
        i += 1;
    }
    block[len] = 0x80;
    let bit_len = (len as i64) * 8;
    block[60] = ((bit_len >> 24) & 0xFF) as u8;
    block[61] = ((bit_len >> 16) & 0xFF) as u8;
    block[62] = ((bit_len >> 8) & 0xFF) as u8;
    block[63] = (bit_len & 0xFF) as u8;

    sha256_compress(out_words, &block, &k);
}

fn main() {
    let mut digest: [u32; 8] = [0; 8];

    // NIST vector 1: SHA-256("") = e3b0c442 98fc1c14 9afbf4c8 996fb924 ...
    sha256_short("", &mut digest);
    assert_eq!(digest[0], 0xe3b0c442);
    assert_eq!(digest[1], 0x98fc1c14);
    assert_eq!(digest[7], 0x7852b855);
    println!("sha256('') w0={} w7={}", digest[0], digest[7]);

    // NIST vector 2: SHA-256("abc") = ba7816bf 8f01cfea 414140de 5dae2223 ... f20015ad
    sha256_short("abc", &mut digest);
    assert_eq!(digest[0], 0xba7816bf);
    assert_eq!(digest[1], 0x8f01cfea);
    assert_eq!(digest[7], 0xf20015ad);
    println!("sha256('abc') w0={} w7={}", digest[0], digest[7]);

    // NIST vector 3: SHA-256("hello world") = b94d27b9 934d3e08 ... e2efcde9
    sha256_short("hello world", &mut digest);
    assert_eq!(digest[0], 0xb94d27b9);
    assert_eq!(digest[7], 0xe2efcde9);
    println!("sha256('hello world') w0={} w7={}", digest[0], digest[7]);
}
