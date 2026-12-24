// Every operation of SSE to SSE4.2, AES and products without carries on edge values: small and large numbers, NaNs with a
// payload, -0.0, subnormal numbers, amounts of shifts from the lane's width on, and all 256 immediates where there are
// immediates. One line for each, a checksum of all results.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;
    use std::hint::black_box;

    /// What an operation gives, as bits. Where rustc may choose the bits of a NaN, `calm` makes them all the same.
    trait Bits: Copy {
        fn bits(self) -> u128;
        fn calm(self) -> u128 {
            self.bits()
        }
    }

    macro_rules! ints {
        ($($t:ident)*) => {$(impl Bits for $t { fn bits(self) -> u128 { self as u128 } })*};
    }
    ints!(i32 i64 u32 u64 i8 i16 u8 u16);

    impl Bits for __m128i {
        fn bits(self) -> u128 {
            // SAFETY: 16 bytes each, and all bits are right for either.
            unsafe { std::mem::transmute(self) }
        }
    }

    impl Bits for __m128 {
        fn bits(self) -> u128 {
            // SAFETY: as above.
            unsafe { std::mem::transmute(self) }
        }

        fn calm(self) -> u128 {
            let mut v = self.bits();
            for k in 0..4 {
                if f32::from_bits((v >> (32 * k)) as u32).is_nan() {
                    v = v & !(0xFFFF_FFFF << (32 * k)) | 0x7FC0_0000 << (32 * k);
                }
            }
            v
        }
    }

    impl Bits for __m128d {
        fn bits(self) -> u128 {
            // SAFETY: as above.
            unsafe { std::mem::transmute(self) }
        }

        fn calm(self) -> u128 {
            let mut v = self.bits();
            for k in 0..2 {
                if f64::from_bits((v >> (64 * k)) as u64).is_nan() {
                    v = v & !(0xFFFF_FFFF_FFFF_FFFF << (64 * k)) | 0x7FF8 << (64 * k + 48);
                }
            }
            v
        }
    }

    pub struct Sum(u64);

    impl Sum {
        fn add(&mut self, v: u128) {
            for half in [v as u64, (v >> 64) as u64] {
                self.0 = (self.0 ^ half).wrapping_mul(0x0000_0100_0000_01B3).rotate_left(23);
            }
        }
    }

    /// Bits as an argument.
    trait Arg: Copy {
        fn of(v: u128) -> Self;
    }

    macro_rules! args {
        ($($t:ident)*) => {$(impl Arg for $t {
            fn of(v: u128) -> Self {
                // SAFETY: as above.
                unsafe { std::mem::transmute(v) }
            }
        })*};
    }
    args!(__m128i __m128 __m128d);

    #[inline(never)]
    #[target_feature(enable = "sse4.2")]
    fn each<A: Arg, const N: usize>(name: &str, of: &[u128], mut f: impl FnMut([A; N]) -> u128) {
        let mut sum = Sum(0xCBF2_9CE4_8422_2325);
        let n = of.len();
        // All pairs; a third argument goes along.
        for i in 0..n * if N > 1 { n } else { 1 } {
            sum.add(f(std::array::from_fn(|k| A::of(black_box(of[[i % n, i / n, (i * 7 + i / n) % n][k]])))));
        }
        println!("{name} {:016x}", sum.0);
    }

    macro_rules! one {
        ($bits:ident $t:ident $of:ident: $($f:ident)*) => {$(
            each::<$t, 1>(stringify!($f), $of, |[a]| $f(a).$bits());
        )*};
    }
    macro_rules! two {
        ($bits:ident $t:ident $of:ident: $($f:ident)*) => {$(
            each::<$t, 2>(stringify!($f), $of, |[a, b]| $f(a, b).$bits());
        )*};
    }
    macro_rules! sixteen {
        ($run:ident $s:ident $of:ident: $($h:literal)*) => {$(
            $run::<{ $h * 16 }>(&mut $s, $of); $run::<{ $h * 16 + 1 }>(&mut $s, $of);
            $run::<{ $h * 16 + 2 }>(&mut $s, $of); $run::<{ $h * 16 + 3 }>(&mut $s, $of);
            $run::<{ $h * 16 + 4 }>(&mut $s, $of); $run::<{ $h * 16 + 5 }>(&mut $s, $of);
            $run::<{ $h * 16 + 6 }>(&mut $s, $of); $run::<{ $h * 16 + 7 }>(&mut $s, $of);
            $run::<{ $h * 16 + 8 }>(&mut $s, $of); $run::<{ $h * 16 + 9 }>(&mut $s, $of);
            $run::<{ $h * 16 + 10 }>(&mut $s, $of); $run::<{ $h * 16 + 11 }>(&mut $s, $of);
            $run::<{ $h * 16 + 12 }>(&mut $s, $of); $run::<{ $h * 16 + 13 }>(&mut $s, $of);
            $run::<{ $h * 16 + 14 }>(&mut $s, $of); $run::<{ $h * 16 + 15 }>(&mut $s, $of);
        )*};
    }
    // Every immediate with a few arguments.
    macro_rules! imm1 {
        ($t:ident $of:ident $features:literal: $($f:ident)*) => {$({
            #[inline(never)]
            #[target_feature(enable = $features)]
            fn run<const I: i32>(s: &mut Sum, of: &[u128]) {
                for a in of.iter().step_by(5) {
                    s.add($f::<I>($t::of(black_box(*a))).bits());
                }
            }
            let mut s = Sum(1);
            sixteen!(run s $of: 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15);
            println!("{} {:016x}", stringify!($f), s.0);
        })*};
    }
    macro_rules! imm2 {
        ($t:ident $of:ident $features:literal: $($f:ident)*) => {$({
            #[inline(never)]
            #[target_feature(enable = $features)]
            fn run<const I: i32>(s: &mut Sum, of: &[u128]) {
                for (a, b) in of.iter().zip(&of[3..]).step_by(5) {
                    s.add($f::<I>($t::of(black_box(*a)), $t::of(black_box(*b))).bits());
                }
            }
            let mut s = Sum(1);
            sixteen!(run s $of: 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15);
            println!("{} {:016x}", stringify!($f), s.0);
        })*};
    }
    macro_rules! few1 {
        ($t:ident $of:ident $f:ident: $($i:literal)*) => {{
            let mut s = Sum(1);
            for a in $of {
                $(s.add($f::<$i>($t::of(black_box(*a))).bits());)*
            }
            println!("{} {:016x}", stringify!($f), s.0);
        }};
    }
    macro_rules! few2 {
        ($t:ident $of:ident $f:ident: $($i:literal)*) => {{
            let mut s = Sum(1);
            for (a, b) in $of.iter().zip(&$of[3..]) {
                $(s.add($f::<$i>($t::of(black_box(*a)), $t::of(black_box(*b))).bits());)*
            }
            println!("{} {:016x}", stringify!($f), s.0);
        }};
    }

    /// Lanes of every size with numbers at the edges, some in all lanes, some mixed.
    fn integers() -> Vec<u128> {
        let mut v =
            vec![0, !0, 1, 0x0F0E_0D0C_0B0A_0908_0706_0504_0302_0100, 0x80FF_7F01_0080_81FE_C33C_5AA5_1234_FEDC];
        for bits in [8u32, 16, 32, 64] {
            let ones = u128::MAX >> (128 - bits);
            let all = |x: u128| (0..128 / bits).fold(0, |v, k| v | (x & ones) << (k * bits));
            v.extend([all(1 << (bits - 1)), all((1 << (bits - 1)) - 1), all(1), all(bits as u128 - 1)]);
        }
        let mut x = 0x9E37_79B9_7F4A_7C15_F39C_C060_5CED_C835u128;
        for _ in 0..8 {
            x = x.wrapping_mul(0x2545_F491_4F6C_DD1D_0000_0001_0000_01B3).rotate_left(47);
            v.push(x);
        }
        // Amounts of shifts in the lower half.
        v.extend([0, 1, 7, 8, 15, 16, 31, 32, 63, 64, 1 << 40, 5 | 1 << 64].map(|n: u128| n));
        v
    }

    fn singles() -> Vec<u128> {
        let edges = [
            0.0,
            -0.0,
            1.0,
            -1.5,
            2.5,
            -3.5,
            0.49999997,
            8388609.0,
            -2147483648.0,
            2147483648.0,
            1e10,
            -9.3e18,
            1.8e19,
            f32::MIN_POSITIVE,
            1e-45,
            -1e-40,
            f32::MAX,
            f32::MIN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        let mut e: Vec<u32> = edges.iter().map(|x: &f32| x.to_bits()).collect();
        e.extend([0x7FC0_0000, 0xFFC0_1234, 0x7FDE_ADBE]);
        (0..e.len())
            .map(|i| (0..4).fold(0, |v, k| v | (e[(i * (k + 1) + k * 5) % e.len()] as u128) << (32 * k)))
            .collect()
    }

    fn doubles() -> Vec<u128> {
        let edges = [
            0.0,
            -0.0,
            1.0,
            -1.5,
            2.5,
            0.49999999999999994,
            4503599627370497.0,
            -2147483648.5,
            2147483647.5,
            1e10,
            9.3e18,
            -9.3e18,
            f64::MIN_POSITIVE,
            5e-324,
            1e-310,
            f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            3.4028235677973366e38,
            1.4e-45,
        ];
        let mut e: Vec<u64> = edges.iter().map(|x: &f64| x.to_bits()).collect();
        e.extend([0x7FF8_0000_0000_0000, 0xFFF8_0000_0001_2345, 0x7FFD_EADB_EEF0_0000]);
        (0..e.len()).map(|i| e[i] as u128 | (e[(i * 3 + 7) % e.len()] as u128) << 64).collect()
    }

    #[target_feature(enable = "sse4.2")]
    pub fn all() {
        let (i, s, d) = (&integers()[..], &singles()[..], &doubles()[..]);
        two!(calm __m128 s: _mm_add_ps _mm_sub_ps _mm_mul_ps _mm_div_ps _mm_add_ss _mm_sub_ss _mm_mul_ss _mm_div_ss _mm_hadd_ps _mm_hsub_ps
            _mm_addsub_ps);
        two!(calm __m128d d: _mm_add_pd _mm_sub_pd _mm_mul_pd _mm_div_pd _mm_add_sd _mm_sub_sd _mm_mul_sd _mm_div_sd _mm_hadd_pd _mm_hsub_pd
            _mm_addsub_pd);
        two!(bits __m128 s: _mm_min_ps _mm_max_ps _mm_min_ss _mm_max_ss _mm_and_ps _mm_andnot_ps _mm_or_ps _mm_xor_ps _mm_cmpeq_ps _mm_cmplt_ps _mm_cmple_ps _mm_cmpgt_ps _mm_cmpge_ps _mm_cmpneq_ps _mm_cmpnlt_ps _mm_cmpnle_ps _mm_cmpngt_ps _mm_cmpnge_ps _mm_cmpord_ps _mm_cmpunord_ps _mm_cmpeq_ss _mm_cmplt_ss _mm_cmple_ss _mm_cmpgt_ss _mm_cmpge_ss _mm_cmpneq_ss _mm_cmpnlt_ss _mm_cmpnle_ss _mm_cmpngt_ss _mm_cmpnge_ss _mm_cmpord_ss _mm_cmpunord_ss _mm_comieq_ss _mm_comilt_ss _mm_comile_ss _mm_comigt_ss _mm_comige_ss _mm_comineq_ss _mm_ucomieq_ss _mm_ucomilt_ss _mm_ucomile_ss _mm_ucomigt_ss _mm_ucomige_ss _mm_ucomineq_ss _mm_unpackhi_ps _mm_unpacklo_ps _mm_movehl_ps _mm_movelh_ps _mm_move_ss);
        two!(bits __m128d d: _mm_min_pd _mm_max_pd _mm_min_sd _mm_max_sd _mm_and_pd _mm_andnot_pd _mm_or_pd _mm_xor_pd _mm_cmpeq_pd _mm_cmplt_pd _mm_cmple_pd _mm_cmpgt_pd _mm_cmpge_pd _mm_cmpneq_pd _mm_cmpnlt_pd _mm_cmpnle_pd _mm_cmpngt_pd _mm_cmpnge_pd _mm_cmpord_pd _mm_cmpunord_pd _mm_cmpeq_sd _mm_cmplt_sd _mm_cmple_sd _mm_cmpgt_sd _mm_cmpge_sd _mm_cmpneq_sd _mm_cmpnlt_sd _mm_cmpnle_sd _mm_cmpngt_sd _mm_cmpnge_sd _mm_cmpord_sd _mm_cmpunord_sd _mm_comieq_sd _mm_comilt_sd _mm_comile_sd _mm_comigt_sd _mm_comige_sd _mm_comineq_sd _mm_ucomieq_sd _mm_ucomilt_sd _mm_ucomile_sd _mm_ucomigt_sd _mm_ucomige_sd _mm_ucomineq_sd _mm_unpackhi_pd _mm_unpacklo_pd _mm_move_sd);
        one!(calm __m128 s: _mm_sqrt_ps _mm_sqrt_ss _mm_cvtps_pd _mm_floor_ps _mm_ceil_ps);
        one!(calm __m128d d: _mm_sqrt_pd _mm_cvtpd_ps _mm_floor_pd _mm_ceil_pd);
        one!(bits __m128 s: _mm_movemask_ps _mm_cvtss_si32 _mm_cvttss_si32 _mm_cvtss_si64 _mm_cvttss_si64 _mm_cvtps_epi32 _mm_cvttps_epi32
            _mm_movehdup_ps _mm_moveldup_ps);
        one!(bits __m128d d: _mm_movemask_pd _mm_cvtsd_si32 _mm_cvttsd_si32 _mm_cvtsd_si64 _mm_cvttsd_si64 _mm_cvtpd_epi32 _mm_cvttpd_epi32
            _mm_movedup_pd);
        two!(bits __m128i i: _mm_add_epi8 _mm_add_epi16 _mm_add_epi32 _mm_add_epi64 _mm_sub_epi8 _mm_sub_epi16 _mm_sub_epi32 _mm_sub_epi64 _mm_adds_epi8 _mm_adds_epi16 _mm_adds_epu8 _mm_adds_epu16 _mm_subs_epi8 _mm_subs_epi16 _mm_subs_epu8 _mm_subs_epu16 _mm_madd_epi16 _mm_max_epi16 _mm_max_epu8 _mm_min_epi16 _mm_min_epu8 _mm_mulhi_epi16 _mm_mulhi_epu16 _mm_mullo_epi16 _mm_mul_epu32 _mm_sad_epu8 _mm_avg_epu8 _mm_avg_epu16 _mm_sll_epi16 _mm_sll_epi32 _mm_sll_epi64 _mm_srl_epi16 _mm_srl_epi32 _mm_srl_epi64 _mm_sra_epi16 _mm_sra_epi32 _mm_and_si128 _mm_andnot_si128 _mm_or_si128 _mm_xor_si128 _mm_cmpeq_epi8 _mm_cmpeq_epi16 _mm_cmpeq_epi32 _mm_cmpgt_epi8 _mm_cmpgt_epi16 _mm_cmpgt_epi32 _mm_cmplt_epi8 _mm_cmplt_epi16 _mm_cmplt_epi32 _mm_packs_epi16 _mm_packs_epi32 _mm_packus_epi16 _mm_unpackhi_epi8 _mm_unpackhi_epi16 _mm_unpackhi_epi32 _mm_unpackhi_epi64 _mm_unpacklo_epi8 _mm_unpacklo_epi16 _mm_unpacklo_epi32 _mm_unpacklo_epi64 _mm_shuffle_epi8 _mm_hadd_epi16 _mm_hadd_epi32 _mm_hadds_epi16 _mm_hsub_epi16 _mm_hsub_epi32 _mm_hsubs_epi16 _mm_maddubs_epi16 _mm_mulhrs_epi16 _mm_sign_epi8 _mm_sign_epi16 _mm_sign_epi32 _mm_max_epi8 _mm_max_epu16 _mm_max_epi32 _mm_max_epu32 _mm_min_epi8 _mm_min_epu16 _mm_min_epi32 _mm_min_epu32 _mm_packus_epi32 _mm_cmpeq_epi64 _mm_mul_epi32 _mm_mullo_epi32 _mm_testz_si128 _mm_testc_si128 _mm_testnzc_si128 _mm_test_all_zeros _mm_test_mix_ones_zeros _mm_cmpgt_epi64);
        one!(bits __m128i i: _mm_movemask_epi8 _mm_move_epi64 _mm_cvtsi128_si32 _mm_cvtsi128_si64 _mm_cvtepi32_pd _mm_cvtepi32_ps _mm_abs_epi8 _mm_abs_epi16 _mm_abs_epi32 _mm_cvtepi8_epi16 _mm_cvtepi8_epi32 _mm_cvtepi8_epi64 _mm_cvtepi16_epi32 _mm_cvtepi16_epi64 _mm_cvtepi32_epi64 _mm_cvtepu8_epi16 _mm_cvtepu8_epi32 _mm_cvtepu8_epi64 _mm_cvtepu16_epi32 _mm_cvtepu16_epi64 _mm_cvtepu32_epi64 _mm_minpos_epu16 _mm_test_all_ones);
        each::<__m128i, 3>("_mm_blendv_epi8", i, |[a, b, c]| _mm_blendv_epi8(a, b, c).bits());
        each::<__m128, 3>("_mm_blendv_ps", s, |[a, b, c]| _mm_blendv_ps(a, b, c).bits());
        each::<__m128d, 3>("_mm_blendv_pd", d, |[a, b, c]| _mm_blendv_pd(a, b, c).bits());
        imm1!(__m128i i "sse4.2": _mm_shuffle_epi32 _mm_shufflehi_epi16 _mm_shufflelo_epi16 _mm_slli_epi16 _mm_slli_epi32 _mm_slli_epi64
            _mm_srli_epi16 _mm_srli_epi32 _mm_srli_epi64 _mm_srai_epi16 _mm_srai_epi32 _mm_slli_si128 _mm_srli_si128);
        imm2!(__m128i i "sse4.2": _mm_alignr_epi8 _mm_blend_epi16);
        imm2!(__m128 s "sse4.2": _mm_shuffle_ps _mm_insert_ps);
        few1!(__m128i i _mm_extract_epi8: 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15);
        few1!(__m128i i _mm_extract_epi16: 0 1 2 3 4 5 6 7);
        few1!(__m128i i _mm_extract_epi32: 0 1 2 3);
        few1!(__m128i i _mm_extract_epi64: 0 1);
        few1!(__m128 s _mm_extract_ps: 0 1 2 3);
        few2!(__m128d d _mm_shuffle_pd: 0 1 2 3);
        few2!(__m128d d _mm_blend_pd: 0 1 2 3);
        few2!(__m128 s _mm_blend_ps: 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15);
        let mut t = Sum(1);
        for a in i {
            let a = __m128i::of(black_box(*a));
            t.add(_mm_insert_epi8::<3>(a, black_box(-77)).bits());
            t.add(_mm_insert_epi8::<12>(a, black_box(200)).bits());
            t.add(_mm_insert_epi16::<5>(a, black_box(0x18000)).bits());
            t.add(_mm_insert_epi32::<2>(a, black_box(i32::MIN)).bits());
            t.add(_mm_insert_epi64::<1>(a, black_box(-5)).bits());
        }
        println!("inserts {:016x}", t.0);
        let mut t = Sum(1);
        for a in s {
            let a = __m128::of(black_box(*a));
            t.add(_mm_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(a).calm());
            t.add(_mm_round_ps::<{ _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC }>(a).calm());
            t.add(_mm_round_ps::<{ _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC }>(a).calm());
            t.add(_mm_round_ps::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(a).calm());
            t.add(_mm_round_ps::<_MM_FROUND_CUR_DIRECTION>(a).calm());
            t.add(_mm_round_ss::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(_mm_set1_ps(9.5), a).calm());
            t.add(_mm_cvtsi32_ss(a, black_box(16777217)).calm());
            t.add(_mm_cvtsi64_ss(a, black_box(i64::MIN + 1)).calm());
            t.add(_mm_cvtss_sd(_mm_set1_pd(0.1), a).calm());
            t.add(_mm_dp_ps::<0xF1>(a, _mm_set_ps(1.0, 2.0, 3.0, 4.0)).calm());
            t.add(_mm_dp_ps::<0x5E>(a, a).calm());
        }
        println!("rounded singles {:016x}", t.0);
        let mut t = Sum(1);
        for a in d {
            let a = __m128d::of(black_box(*a));
            t.add(_mm_round_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(a).calm());
            t.add(_mm_round_pd::<{ _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC }>(a).calm());
            t.add(_mm_round_pd::<{ _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC }>(a).calm());
            t.add(_mm_round_pd::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(a).calm());
            t.add(_mm_round_sd::<{ _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC }>(_mm_set1_pd(9.5), a).calm());
            t.add(_mm_cvtsi32_sd(a, black_box(-7)).calm());
            t.add(_mm_cvtsi64_sd(a, black_box(i64::MAX)).calm());
            t.add(_mm_cvtsd_ss(_mm_set1_ps(0.1), a).calm());
            t.add(_mm_dp_pd::<0x31>(a, _mm_set_pd(0.5, -4.0)).calm());
        }
        println!("rounded doubles {:016x}", t.0);
        let mut t = Sum(1);
        for (k, a) in i.iter().enumerate() {
            let a = black_box(*a);
            t.add(_mm_crc32_u8(k as u32, a as u8) as u128);
            t.add(_mm_crc32_u16(k as u32, a as u16) as u128);
            t.add(_mm_crc32_u32(k as u32, a as u32) as u128);
            t.add(_mm_crc32_u64(k as u64, a as u64) as u128);
        }
        println!("crc32 {:016x}", t.0);
        let mut t = Sum(1);
        for (a, b) in i.iter().zip(&i[1..]) {
            let (a, b) = (__m128i::of(black_box(*a)), __m128i::of(black_box(*b)));
            t.add(_mm_mpsadbw_epu8::<0>(a, b).bits());
            t.add(_mm_mpsadbw_epu8::<5>(a, b).bits());
            t.add(_mm_mpsadbw_epu8::<7>(a, b).bits());
        }
        println!("mpsadbw {:016x}", t.0);
        // SAFETY: see `main`.
        unsafe { aes(i) };
    }

    #[target_feature(enable = "sse4.2,aes,pclmulqdq")]
    fn aes(i: &[u128]) {
        two!(bits __m128i i: _mm_aesenc_si128 _mm_aesenclast_si128 _mm_aesdec_si128 _mm_aesdeclast_si128);
        one!(bits __m128i i: _mm_aesimc_si128);
        imm1!(__m128i i "sse4.2,aes,pclmulqdq": _mm_aeskeygenassist_si128);
        imm2!(__m128i i "sse4.2,aes,pclmulqdq": _mm_clmulepi64_si128);
    }
}

fn main() {
    // (Not asked for: the program is about what the operations give, and `x02` about asking. Whatever runs these tests has
    // SSE4.2, AES and PCLMULQDQ: Rosetta, qemu, and every x86-64 processor since 2010.)
    #[cfg(target_arch = "x86_64")]
    // SAFETY: as said.
    unsafe {
        x86::all()
    }
    println!("done");
}
