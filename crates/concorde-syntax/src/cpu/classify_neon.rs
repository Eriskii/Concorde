//! NEON classification, 16 tokens per step: the same classes as `classify::classify_scalar`.
//!
//! Per step the kind table is applied with `tbl`, the identifier class comes from the low byte of `aux` (when
//! `aux < 60` and not raw), the punctuation class from a 128-entry `tbl` lookup, the doc class from the flags, and the
//! four are merged with the kind masks. Lanes that can take part in gluing (a joint punct, or a punct after a joint
//! punct) are fixed up afterwards by the scalar neighbour logic; they are a few percent of the tokens.

use super::classify::{KIND_TABLES, PUNCT, Tokens, classify_punct, classify_scalar};
use crate::classes as c;
use concorde_lex::{TokenFlags, TokenKind};
use std::arch::aarch64::*;

/// Narrows four u32 comparison masks to one u8 mask.
#[inline(always)]
unsafe fn narrow(m0: uint32x4_t, m1: uint32x4_t, m2: uint32x4_t, m3: uint32x4_t) -> uint8x16_t {
    unsafe {
        let a = vcombine_u16(vmovn_u32(m0), vmovn_u32(m1));
        let b = vcombine_u16(vmovn_u32(m2), vmovn_u32(m3));
        vcombine_u8(vmovn_u16(a), vmovn_u16(b))
    }
}

pub fn classify_range(t: &Tokens, lo: usize, hi: usize, out: &mut [u8]) {
    debug_assert_eq!(out.len(), hi - lo);
    let n = t.n();
    assert!(hi <= n && t.flags.len() >= n && t.aux.len() >= n);
    let (punct_kind, joint_flag) = (TokenKind::Punct as u8, TokenFlags::JOINT);
    let prev_joint = lo > 0 && t.kind[lo - 1] == punct_kind && t.flags[lo - 1] & joint_flag != 0;
    let mut i = lo;
    // SAFETY: every load reads 16 tokens at `i` with `i + 16 <= hi <= n` and every store writes 16 bytes of `out` at
    // `i - lo` with the same bound; the tables are statics of the sizes `vld1q_u8_x2/x4` read.
    unsafe {
        let class_tab = vld1q_u8_x2(KIND_TABLES.0.as_ptr());
        let pt0 = vld1q_u8_x4(PUNCT.as_ptr());
        let pt1 = vld1q_u8_x4(PUNCT.as_ptr().add(64));
        let v = |x: u8| vdupq_n_u8(x);
        // Single-table lookup replaces four u32 comparisons + narrowing per contextual name (`S_REUSE`, `S_PIN`, `S_K`).
        const BASE: u32 = concorde_lex::sym::S_REUSE;
        const _: () = assert!(
            concorde_lex::sym::S_PIN >= BASE
                && concorde_lex::sym::S_PIN - BASE < 16
                && concorde_lex::sym::S_K >= BASE
                && concorde_lex::sym::S_K - BASE < 16
        );
        const NAMES: [u8; 16] = {
            let mut names = [c::IDENT; 16];
            names[0] = c::REUSE;
            names[(concorde_lex::sym::S_PIN - BASE) as usize] = c::PIN;
            names[(concorde_lex::sym::S_K - BASE) as usize] = c::BUILTIN;
            names
        };
        let names = vld1q_u8(NAMES.as_ptr());
        let mut prev_vec = vsetq_lane_u8::<15>(if prev_joint { 0xFF } else { 0 }, v(0));
        while i + 16 <= hi {
            let k = vld1q_u8(t.kind.as_ptr().add(i));
            let f = vld1q_u8(t.flags.as_ptr().add(i));
            let ap = t.aux.as_ptr().add(i);
            let (a0, a1, a2, a3) = (vld1q_u32(ap), vld1q_u32(ap.add(4)), vld1q_u32(ap.add(8)), vld1q_u32(ap.add(12)));
            let alo = vcombine_u8(
                vmovn_u16(vcombine_u16(vmovn_u32(a0), vmovn_u32(a1))),
                vmovn_u16(vcombine_u16(vmovn_u32(a2), vmovn_u32(a3))),
            );
            let c60 = vdupq_n_u32(c::IDENT as u32);
            let lt60 = narrow(vcltq_u32(a0, c60), vcltq_u32(a1, c60), vcltq_u32(a2, c60), vcltq_u32(a3, c60));
            let c256 = vdupq_n_u32(256);
            let ge256 = narrow(vcgeq_u32(a0, c256), vcgeq_u32(a1, c256), vcgeq_u32(a2, c256), vcgeq_u32(a3, c256));
            // Constant classes by kind (kinds >= 32 are errors).
            let mut cls = vbslq_u8(vcgeq_u8(k, v(32)), v(c::ERROR), vqtbl2q_u8(class_tab, k));
            // Identifiers (an older edition's keyword, `WEAK`, is `IDENT`, its `dyn` `DYN_2015`).
            let ident_ok = vandq_u8(lt60, vceqzq_u8(vandq_u8(f, v(TokenFlags::RAW))));
            let weak = vtstq_u8(f, v(TokenFlags::WEAK));
            let weak_cls = vbslq_u8(vceqq_u8(alo, v(concorde_lex::sym::KW_DYN as u8)), v(c::DYN_2015), v(c::IDENT));
            let kw = vbslq_u8(weak, weak_cls, alo);
            // The contextual keywords among the other names (`classify::contextual_class`).
            // Raw identifiers and dynamic symbol IDs (`>= 256`) must miss despite low-byte preseed collisions.
            let skip = vorrq_u8(ge256, vtstq_u8(f, v(TokenFlags::RAW)));
            let index = vorrq_u8(skip, vsubq_u8(alo, v(BASE as u8)));
            let other = vqtbx1q_u8(v(c::IDENT), names, index);
            cls = vbslq_u8(vceqzq_u8(k), vbslq_u8(ident_ok, kw, other), cls);
            // Punctuation.
            let p = vorrq_u8(vqtbl4q_u8(pt0, alo), vqtbl4q_u8(pt1, vsubq_u8(alo, v(64))));
            let p = vbslq_u8(vorrq_u8(vceqzq_u8(p), ge256), v(c::PUNCT_OTHER), p);
            let is_punct = vceqq_u8(k, v(punct_kind));
            cls = vbslq_u8(is_punct, p, cls);
            // Doc comments.
            let doc = vbslq_u8(vtstq_u8(f, v(TokenFlags::DOC_INNER)), v(c::DOC_INNER), v(c::DOC_OUTER));
            cls = vbslq_u8(vceqq_u8(k, v(TokenKind::DocComment as u8)), doc, cls);
            vst1q_u8(out.as_mut_ptr().add(i - lo), cls);
            // Gluing: fix up joint puncts and the puncts after them (4-bit nibble mask per lane, zero stack spill).
            let joint = vandq_u8(is_punct, vtstq_u8(f, v(joint_flag)));
            let cand = vorrq_u8(joint, vandq_u8(is_punct, vextq_u8::<15>(prev_vec, joint)));
            let mut bits = vget_lane_u64::<0>(vreinterpret_u64_u8(vshrn_n_u16::<4>(vreinterpretq_u16_u8(cand))));
            while bits != 0 {
                let l = (bits.trailing_zeros() >> 2) as usize;
                bits &= !(0xFu64 << (l * 4));
                out[i - lo + l] = classify_punct(t, i + l, n);
            }
            prev_vec = joint;
            i += 16;
        }
    }
    if i < hi {
        // Tail: the portable loop reads the previous token itself.
        classify_scalar(t, i, hi, &mut out[i - lo..]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tiny deterministic generator (xorshift).
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    #[test]
    fn contextual_names_do_not_alias_raw_or_dynamic_symbols() {
        use concorde_lex::sym::{S_K, S_PIN, S_REUSE};
        let mut aux = [S_K; 32];
        let mut flags = [0; 32];
        let mut expected = [c::IDENT; 32];
        for (i, (id, class)) in [(S_K, c::BUILTIN), (S_REUSE, c::REUSE), (S_PIN, c::PIN)].into_iter().enumerate() {
            aux[i] = id;
            expected[i] = class;
            aux[i + 3] = id;
            flags[i + 3] = TokenFlags::RAW;
            aux[i + 6] = id + 256;
        }
        expected[9..].fill(c::BUILTIN);
        let t = Tokens { kind: &[0; 32], flags: &flags, lo: &[], aux: &aux, file_start: &[0, 32] };
        let mut got = [0; 32];
        classify_range(&t, 0, 32, &mut got);
        assert_eq!(got, expected);
    }

    #[test]
    fn neon_equals_scalar_on_random_tokens() {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let chars = *b":-=>.,;#!&|+*<(";
        for round in 0..400 {
            let n = 1 + (rng.next() % 300) as usize;
            let mut kind = vec![0u8; n];
            let mut flags = vec![0u8; n];
            let mut aux = vec![0u32; n];
            for i in 0..n {
                let r = rng.next();
                // Mostly valid kinds, a few invalid ones; puncts biased to the gluing characters.
                kind[i] = if r.is_multiple_of(50) { 21 + (r >> 8) as u8 % 20 } else { ((r >> 3) % 21) as u8 };
                flags[i] = ((r >> 16) & 0x2F) as u8 | if r.is_multiple_of(3) { TokenFlags::JOINT } else { 0 };
                aux[i] = match (r >> 24) % 6 {
                    0 => (r >> 32) as u32 % 140,
                    1 => (r >> 32) as u32,
                    2..=4 => chars[(r >> 32) as usize % chars.len()] as u32,
                    _ => 200 + (r >> 32) as u32 % 100,
                };
            }
            let lo_off = (rng.next() % 20) as usize % n;
            let hi_off = n - (rng.next() % 20) as usize % (n - lo_off);
            let t = Tokens { kind: &kind, flags: &flags, lo: &aux, aux: &aux, file_start: &[0, 1] };
            let (mut a, mut b) = (vec![0u8; hi_off - lo_off], vec![1u8; hi_off - lo_off]);
            classify_scalar(&t, lo_off, hi_off, &mut a);
            classify_range(&t, lo_off, hi_off, &mut b);
            assert_eq!(a, b, "round {round}, range {lo_off}..{hi_off} of {n}");
        }
    }
}
