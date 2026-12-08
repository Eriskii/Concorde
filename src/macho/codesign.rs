//! Apple ad-hoc linker-signed SHA-256 `LC_CODE_SIGNATURE` emitter and pure-Rust FIPS 180-4 SHA-256.

use super::{
    CS_ADHOC, CS_EXECSEG_MAIN_BINARY, CS_HASHTYPE_SHA256, CS_LINKER_SIGNED, CS_PAGE_SHIFT, CS_PAGE_SIZE, CS_VERSION,
    CSMAGIC_CODEDIRECTORY, CSMAGIC_EMBEDDED_SIGNATURE, CSSLOT_CODEDIRECTORY, push_u32_be, push_u64_be,
};

// --- Apple Ad-Hoc Linker-Signed SHA-256 `LC_CODE_SIGNATURE` ---

pub(super) fn build_adhoc_code_signature(
    binary_prefix: &[u8],
    ident: &str,
    exec_seg_limit: u64,
    padded_size: usize,
) -> Vec<u8> {
    let code_limit = binary_prefix.len();
    let n_code_slots = code_limit.div_ceil(CS_PAGE_SIZE);
    let cd_header_len: u32 = 88; // CS_CodeDirectory v=0x20400 (through execSegFlags)
    let ident_len_nul = (ident.len() + 1) as u32;
    let hash_offset = cd_header_len + ident_len_nul;
    let cd_len = hash_offset + (n_code_slots as u32) * 32;
    let superblob_len = 20 + cd_len;

    let mut blob = Vec::with_capacity(padded_size);

    // CS_SuperBlob (big-endian)
    push_u32_be(&mut blob, CSMAGIC_EMBEDDED_SIGNATURE);
    push_u32_be(&mut blob, superblob_len);
    push_u32_be(&mut blob, 1); // count = 1 blob
    // CS_BlobIndex[0]
    push_u32_be(&mut blob, CSSLOT_CODEDIRECTORY);
    push_u32_be(&mut blob, 20); // offset to CodeDirectory

    // CS_CodeDirectory v=0x20400 (88-byte header, big-endian)
    push_u32_be(&mut blob, CSMAGIC_CODEDIRECTORY);
    push_u32_be(&mut blob, cd_len);
    push_u32_be(&mut blob, CS_VERSION);
    push_u32_be(&mut blob, CS_ADHOC | CS_LINKER_SIGNED);
    push_u32_be(&mut blob, hash_offset);
    push_u32_be(&mut blob, cd_header_len); // identOffset = 88
    push_u32_be(&mut blob, 0); // nSpecialSlots
    push_u32_be(&mut blob, n_code_slots as u32);
    push_u32_be(&mut blob, code_limit as u32);
    blob.push(32); // hashSize = 32 bytes (SHA-256)
    blob.push(CS_HASHTYPE_SHA256);
    blob.push(0); // platform
    blob.push(CS_PAGE_SHIFT); // pageSize = 12 (4096 bytes)
    push_u32_be(&mut blob, 0); // spare2
    push_u32_be(&mut blob, 0); // scatterOffset (v20100)
    push_u32_be(&mut blob, 0); // teamOffset (v20200)
    push_u32_be(&mut blob, 0); // spare3 (v20300)
    push_u64_be(&mut blob, 0); // codeLimit64 (v20300)
    push_u64_be(&mut blob, 0); // execSegBase (v20400)
    push_u64_be(&mut blob, exec_seg_limit); // execSegLimit (v20400)
    push_u64_be(&mut blob, CS_EXECSEG_MAIN_BINARY); // execSegFlags (v20400)

    // Identifier C-string
    blob.extend_from_slice(ident.as_bytes());
    blob.push(0);

    // Per-4KB-page SHA-256 digests over [0..code_limit]
    for page in 0..n_code_slots {
        let start = page * CS_PAGE_SIZE;
        let end = (start + CS_PAGE_SIZE).min(code_limit);
        let digest = sha256(&binary_prefix[start..end]);
        blob.extend_from_slice(&digest);
    }

    debug_assert_eq!(blob.len(), superblob_len as usize);
    blob.resize(padded_size, 0);
    blob
}

// --- Pure-Rust FIPS 180-4 SHA-256 (zero external crates) ---

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

const SHA256_H0: [u32; 8] =
    [0x6a09_e667, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a, 0x510e_527f, 0x9b05_688c, 0x1f83_d9ab, 0x5be0_cd19];

#[inline]
fn sha256_compress(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    for i in 0..16 {
        let j = i * 4;
        w[i] = u32::from_be_bytes([block[j], block[j + 1], block[j + 2], block[j + 3]]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
    }

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(SHA256_K[i]).wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

pub(crate) fn sha256(data: &[u8]) -> [u8; 32] {
    let mut state = SHA256_H0;
    let mut chunks = data.chunks_exact(64);
    for chunk in &mut chunks {
        let block: &[u8; 64] = chunk.try_into().unwrap();
        sha256_compress(&mut state, block);
    }

    let rem = chunks.remainder();
    let mut tail = [0u8; 128];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let total_tail_len = if rem.len() < 56 { 64 } else { 128 };
    tail[total_tail_len - 8..total_tail_len].copy_from_slice(&bit_len.to_be_bytes());

    let b0: &[u8; 64] = tail[..64].try_into().unwrap();
    sha256_compress(&mut state, b0);
    if total_tail_len == 128 {
        let b1: &[u8; 64] = tail[64..128].try_into().unwrap();
        sha256_compress(&mut state, b1);
    }

    let mut out = [0u8; 32];
    for (i, &word) in state.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}
