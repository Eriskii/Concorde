// Real-world standard Rust 64-bit unsigned cryptography & PRNG gauntlet:
//   1. SplitMix64 (true unsigned `>>`, `.wrapping_add`, `.wrapping_mul`)
//   2. Xoshiro256** (`[u64; 4]` state, `.rotate_left`)
//   3. SipHash-2-4 (Rust's std HashMap MAC, verified against official Aumasson/Bernstein vectors!)
//   4. High-bit `u64` unsigned `/`, `%`, `<`, `<=`, `>`, `>=`, and `u64` decimal printing.

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> SplitMix64 {
        SplitMix64 { state: seed }
    }

    fn next(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15u64);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9u64);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111ebu64);
        z ^ (z >> 31)
    }
}

struct Xoshiro256 {
    s: [u64; 4],
}

impl Xoshiro256 {
    fn from_seed(seed: u64) -> Xoshiro256 {
        let mut sm = SplitMix64::new(seed);
        let s0 = sm.next();
        let s1 = sm.next();
        let s2 = sm.next();
        let s3 = sm.next();
        Xoshiro256 { s: [s0, s1, s2, s3] }
    }

    fn next(&mut self) -> u64 {
        let res = self.s[1].wrapping_mul(5u64).rotate_left(7).wrapping_mul(9u64);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        res
    }
}

struct SipState {
    v0: u64,
    v1: u64,
    v2: u64,
    v3: u64,
}

impl SipState {
    fn new(k0: u64, k1: u64) -> SipState {
        SipState {
            v0: k0 ^ 0x736f6d6570736575u64,
            v1: k1 ^ 0x646f72616e646f6du64,
            v2: k0 ^ 0x6c7967656e657261u64,
            v3: k1 ^ 0x7465646279746573u64,
        }
    }

    fn sipround(&mut self) {
        self.v0 = self.v0.wrapping_add(self.v1);
        self.v1 = self.v1.rotate_left(13);
        self.v1 ^= self.v0;
        self.v0 = self.v0.rotate_left(32);

        self.v2 = self.v2.wrapping_add(self.v3);
        self.v3 = self.v3.rotate_left(16);
        self.v3 ^= self.v2;

        self.v0 = self.v0.wrapping_add(self.v3);
        self.v3 = self.v3.rotate_left(21);
        self.v3 ^= self.v0;

        self.v2 = self.v2.wrapping_add(self.v1);
        self.v1 = self.v1.rotate_left(17);
        self.v1 ^= self.v2;
        self.v2 = self.v2.rotate_left(32);
    }
}

fn read_le_u64(data: &[u8], off: usize) -> u64 {
    let mut acc: u64 = 0;
    let mut i: usize = 0;
    while i < 8 {
        acc |= (data[off + i] as u64) << ((i * 8) as u64);
        i += 1;
    }
    acc
}

fn siphash_2_4(k0: u64, k1: u64, msg: &[u8]) -> u64 {
    let mut st = SipState::new(k0, k1);
    let n = msg.len();
    let blocks = n / 8;
    let mut b_idx: usize = 0;
    while b_idx < blocks {
        let m = read_le_u64(msg, b_idx * 8);
        st.v3 ^= m;
        st.sipround();
        st.sipround();
        st.v0 ^= m;
        b_idx += 1;
    }
    let mut last: u64 = ((n & 0xFF) as u64) << 56;
    let rem_start = blocks * 8;
    let rem = n - rem_start;
    let mut r: usize = 0;
    while r < rem {
        last |= (msg[rem_start + r] as u64) << ((r * 8) as u64);
        r += 1;
    }
    st.v3 ^= last;
    st.sipround();
    st.sipround();
    st.v0 ^= last;

    st.v2 ^= 0xffu64;
    st.sipround();
    st.sipround();
    st.sipround();
    st.sipround();
    st.v0 ^ st.v1 ^ st.v2 ^ st.v3
}

fn main() {
    let mut rng = Xoshiro256::from_seed(0x0123456789abcdefu64);
    let mut xor_acc: u64 = 0;
    let mut high_bit_cnt: u64 = 0;
    let thresh: u64 = 0x8000000000000000u64;
    let mut i: u64 = 0;
    while i < 1000u64 {
        let v = rng.next();
        xor_acc ^= v;
        if v >= thresh {
            high_bit_cnt += 1;
        }
        i += 1;
    }

    // Official SipHash-2-4 key: bytes 0x00..0x0f in little-endian
    let k0: u64 = 0x0706050403020100u64;
    let k1: u64 = 0x0f0e0d0c0b0a0908u64;
    let mut msg = [0u8; 15];
    let mut m: usize = 0;
    while m < 15 {
        msg[m] = m as u8;
        m += 1;
    }
    // Official SipHash-2-4 test vector for 15-byte message 0x00..0x0e is 0xa129ca6149be45e5!
    let h15 = siphash_2_4(k0, k1, &msg);
    assert_eq!(h15, 0xa129ca6149be45e5u64);
    let h0 = siphash_2_4(k0, k1, &msg[0..0]);
    assert_eq!(h0, 0x726fdb47dd0e0e31u64);

    // High-bit unsigned division, remainder, and comparisons
    let umax: u64 = 0xffffffffffffffffu64;
    let q = umax / 10u64;
    let rem = umax % 10u64;
    let cmp_ok = (umax > 1u64) && (1u64 < umax) && (thresh >= 0x7fffffffffffffffu64);

    println!(
        "u64_ok xor={} hi={} h15={} h0={} q={} rem={} cmp={}",
        xor_acc, high_bit_cnt, h15, h0, q, rem, cmp_ok as i64,
    );
}
