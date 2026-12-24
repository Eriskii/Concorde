// Every operation of SSE to SSE4.2, AES and products without carries on edge values: small and large numbers, NaNs with a
// payload, -0.0, subnormal numbers, amounts of shifts from the lane's width on, and all 256 immediates where there are
// immediates. A checksum of all results for each, compared with those of rustc's build.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;
    use std::hint::black_box;
    use std::sync::atomic::{AtomicUsize, Ordering};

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

    /// How many results there were.
    pub static SAID: AtomicUsize = AtomicUsize::new(0);

    /// The checksum of an operation: says something only where rustc's build has another one. (With an argument on the
    /// command line: every checksum, which is how `WANT` was made.)
    fn said(name: &str, sum: u64) {
        let n = SAID.fetch_add(1, Ordering::Relaxed);
        let line = format!("{name} {sum:016x}");
        if std::env::args().len() > 1 {
            println!("{line}");
        } else if WANT.lines().nth(n) != Some(&line) {
            println!("{line}, but with rustc {:?}", WANT.lines().nth(n));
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
        said(name, sum.0);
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
    // Every immediate with a few arguments. (One loop for all, and a small function for each immediate: with a loop for
    // each this was more code than the compiler has room for with four threads.)
    macro_rules! sixteen {
        ($run:ident: $($h:literal)*) => {
            [$(
                $run::<{ $h * 16 }>, $run::<{ $h * 16 + 1 }>, $run::<{ $h * 16 + 2 }>, $run::<{ $h * 16 + 3 }>,
                $run::<{ $h * 16 + 4 }>, $run::<{ $h * 16 + 5 }>, $run::<{ $h * 16 + 6 }>, $run::<{ $h * 16 + 7 }>,
                $run::<{ $h * 16 + 8 }>, $run::<{ $h * 16 + 9 }>, $run::<{ $h * 16 + 10 }>, $run::<{ $h * 16 + 11 }>,
                $run::<{ $h * 16 + 12 }>, $run::<{ $h * 16 + 13 }>, $run::<{ $h * 16 + 14 }>, $run::<{ $h * 16 + 15 }>,
            )*]
        };
    }
    macro_rules! imm1 {
        ($t:ident $of:ident $features:literal: $($f:ident)*) => {$({
            #[target_feature(enable = $features)]
            fn run<const I: i32>(a: u128) -> u128 {
                $f::<I>($t::of(a)).bits()
            }
            static RUNS: [unsafe fn(u128) -> u128; 256] = sixteen!(run: 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15);
            let mut s = Sum(1);
            for run in &RUNS {
                for a in $of.iter().step_by(5) {
                    // SAFETY: this function has the feature too.
                    s.add(unsafe { run(black_box(*a)) });
                }
            }
            said(stringify!($f), s.0);
        })*};
    }
    macro_rules! imm2 {
        ($t:ident $of:ident $features:literal: $($f:ident)*) => {$({
            #[target_feature(enable = $features)]
            fn run<const I: i32>(a: u128, b: u128) -> u128 {
                $f::<I>($t::of(a), $t::of(b)).bits()
            }
            static RUNS: [unsafe fn(u128, u128) -> u128; 256] = sixteen!(run: 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15);
            let mut s = Sum(1);
            for run in &RUNS {
                for (a, b) in $of.iter().zip(&$of[3..]).step_by(5) {
                    // SAFETY: as above.
                    s.add(unsafe { run(black_box(*a), black_box(*b)) });
                }
            }
            said(stringify!($f), s.0);
        })*};
    }
    macro_rules! few1 {
        ($t:ident $of:ident $f:ident: $($i:literal)*) => {{
            let mut s = Sum(1);
            for a in $of {
                $(s.add($f::<$i>($t::of(black_box(*a))).bits());)*
            }
            said(stringify!($f), s.0);
        }};
    }
    macro_rules! few2 {
        ($t:ident $of:ident $f:ident: $($i:literal)*) => {{
            let mut s = Sum(1);
            for (a, b) in $of.iter().zip(&$of[3..]) {
                $(s.add($f::<$i>($t::of(black_box(*a)), $t::of(black_box(*b))).bits());)*
            }
            said(stringify!($f), s.0);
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
        said("inserts", t.0);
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
        said("rounded singles", t.0);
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
        said("rounded doubles", t.0);
        let mut t = Sum(1);
        for (k, a) in i.iter().enumerate() {
            let a = black_box(*a);
            t.add(_mm_crc32_u8(k as u32, a as u8) as u128);
            t.add(_mm_crc32_u16(k as u32, a as u16) as u128);
            t.add(_mm_crc32_u32(k as u32, a as u32) as u128);
            t.add(_mm_crc32_u64(k as u64, a as u64) as u128);
        }
        said("crc32", t.0);
        let mut t = Sum(1);
        for (a, b) in i.iter().zip(&i[1..]) {
            let (a, b) = (__m128i::of(black_box(*a)), __m128i::of(black_box(*b)));
            t.add(_mm_mpsadbw_epu8::<0>(a, b).bits());
            t.add(_mm_mpsadbw_epu8::<5>(a, b).bits());
            t.add(_mm_mpsadbw_epu8::<7>(a, b).bits());
        }
        said("mpsadbw", t.0);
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

    /// What rustc 1.99.1's build for x86_64-apple-darwin says. (The tests compare with rustc's build for an ARM Mac, which
    /// has none of these operations and says only `done`.)
    #[rustfmt::skip]
    pub const WANT: &str = "\
_mm_add_ps 8e07398fb2cd6cf9
_mm_sub_ps 1b0a50c7cd9c1eff
_mm_mul_ps 45cefe97144a6a95
_mm_div_ps cd0ab14d9fff75ff
_mm_add_ss ed0ea9c74304e8bf
_mm_sub_ss 6cc95b2e5272f04c
_mm_mul_ss 27b2524600c13992
_mm_div_ss c6126d820e92d249
_mm_hadd_ps ae636b7ebc8b6a92
_mm_hsub_ps f1222a8bd3230db0
_mm_addsub_ps 4ebcf947f4ab2347
_mm_add_pd 0a2d7942928043aa
_mm_sub_pd b454f155e958dc95
_mm_mul_pd 29ba5f7875c7085c
_mm_div_pd 5142bd695d4ca4f0
_mm_add_sd 204f33aefd50b44f
_mm_sub_sd 3278d2973280c490
_mm_mul_sd f7ac385455274d8a
_mm_div_sd 4367dfc3882502d4
_mm_hadd_pd a20761ad306dceb0
_mm_hsub_pd 6ada5a2050f1e51b
_mm_addsub_pd 037e663608def620
_mm_min_ps e7405d90ac60d038
_mm_max_ps 845d68c637e3afa2
_mm_min_ss 149a1e23abaeec75
_mm_max_ss b9a30c63751ca2cf
_mm_and_ps 1b7ff2993b8da036
_mm_andnot_ps 3bdb6f6100268808
_mm_or_ps 9e850c8f11ebf73e
_mm_xor_ps 9f6d29b65e3525e6
_mm_cmpeq_ps af40004c730f3f07
_mm_cmplt_ps 7ebc190315578f86
_mm_cmple_ps f6ec078e8977c571
_mm_cmpgt_ps 70015bee9e081d67
_mm_cmpge_ps ecc47a5b031aa4ea
_mm_cmpneq_ps 2657eb745134cb84
_mm_cmpnlt_ps a4ee1de2e308a213
_mm_cmpnle_ps 39d97b36fc156da2
_mm_cmpngt_ps 064a32341bee55bb
_mm_cmpnge_ps 68fc5368f722124d
_mm_cmpord_ps db7bc16bfdf61c5b
_mm_cmpunord_ps 471722402bafb0df
_mm_cmpeq_ss 2113608f2cc34322
_mm_cmplt_ss 438aa52dc812e72d
_mm_cmple_ss eecb2cc590f5af54
_mm_cmpgt_ss a349cdb3974266fb
_mm_cmpge_ss d80bea11a33fc434
_mm_cmpneq_ss b3a6423e9a1c5b72
_mm_cmpnlt_ss 39996370be5dc6df
_mm_cmpnle_ss bcf8766b044e1050
_mm_cmpngt_ss 3e75ac1d33d40e8b
_mm_cmpnge_ss ae0b197f4aa50c7c
_mm_cmpord_ss 1d5105b08cc1d336
_mm_cmpunord_ss 8f8cbf04c2b33b21
_mm_comieq_ss 3d620b69d7e1b880
_mm_comilt_ss c9b7941fac45d500
_mm_comile_ss eea383fca12827e9
_mm_comigt_ss 9ac4b961755b1843
_mm_comige_ss f2249442c05dfac5
_mm_comineq_ss f0bfbc5974dba7bd
_mm_ucomieq_ss 3d620b69d7e1b880
_mm_ucomilt_ss c9b7941fac45d500
_mm_ucomile_ss eea383fca12827e9
_mm_ucomigt_ss 9ac4b961755b1843
_mm_ucomige_ss f2249442c05dfac5
_mm_ucomineq_ss f0bfbc5974dba7bd
_mm_unpackhi_ps 35cb831cff0648ea
_mm_unpacklo_ps 3964465f7ac82012
_mm_movehl_ps 875fd891d5f5f83f
_mm_movelh_ps ee5f4943112108f4
_mm_move_ss dc4917ec757a64d7
_mm_min_pd ed6f721568f8f5b5
_mm_max_pd d944c55ab709914c
_mm_min_sd a482b947756fd6e4
_mm_max_sd 7061b176630bdb40
_mm_and_pd a3017b19d8fcdf2b
_mm_andnot_pd 234f63ef8728cda7
_mm_or_pd 9ea93e5452f7f0ee
_mm_xor_pd 18ab4a2203f7f793
_mm_cmpeq_pd 1128f6c2b1aa3a73
_mm_cmplt_pd 0c4a1610345fb568
_mm_cmple_pd ecbc50b29b1b624d
_mm_cmpgt_pd e2daf469f075b999
_mm_cmpge_pd 0c43f9875e350ca2
_mm_cmpneq_pd e63edd0370cc074a
_mm_cmpnlt_pd 167c14017b99ec7e
_mm_cmpnle_pd cf4704c71082183a
_mm_cmpngt_pd 963f039a7c13a564
_mm_cmpnge_pd 493de746b19dd3fd
_mm_cmpord_pd 77494d43582acff4
_mm_cmpunord_pd 3d74667a301a1096
_mm_cmpeq_sd 3ba234c6b687b73a
_mm_cmplt_sd c2f1e33c464c1352
_mm_cmple_sd f92dabeaf661c8dc
_mm_cmpgt_sd 6bc4c68d73452677
_mm_cmpge_sd b22d9e6d71afc22b
_mm_cmpneq_sd 3fa2c356fe3f48ef
_mm_cmpnlt_sd 0ab1328ab2320403
_mm_cmpnle_sd 0f4898fdf27f24c3
_mm_cmpngt_sd 101c6ef2a469aa0b
_mm_cmpnge_sd 2456829852277989
_mm_cmpord_sd 76206563fc301f95
_mm_cmpunord_sd b8204cfc862872c8
_mm_comieq_sd 3d620b69d7e1b880
_mm_comilt_sd 68bfe419daf3ff4a
_mm_comile_sd cebd92d2b5b71915
_mm_comigt_sd 457c6d20be93c856
_mm_comige_sd 1ae37cdf8e14262e
_mm_comineq_sd f0bfbc5974dba7bd
_mm_ucomieq_sd 3d620b69d7e1b880
_mm_ucomilt_sd 68bfe419daf3ff4a
_mm_ucomile_sd cebd92d2b5b71915
_mm_ucomigt_sd 457c6d20be93c856
_mm_ucomige_sd 1ae37cdf8e14262e
_mm_ucomineq_sd f0bfbc5974dba7bd
_mm_unpackhi_pd be12e530dcc9f7b3
_mm_unpacklo_pd 4ebac083e3ab3d3d
_mm_move_sd 8e3a4c564f9d43c8
_mm_sqrt_ps 51257d346bff8f0e
_mm_sqrt_ss dd4f891c318f08fa
_mm_cvtps_pd 2b9c951980dd2587
_mm_floor_ps 167f94a5b295e5e4
_mm_ceil_ps 3a5ceac2f449c53a
_mm_sqrt_pd 53a420bb091bbc0e
_mm_cvtpd_ps c63690b4b6089cb1
_mm_floor_pd b217d3066f338ec3
_mm_ceil_pd e5dd7df1dad544ef
_mm_movemask_ps 3b13a0542ea5c876
_mm_cvtss_si32 11ddaa02d4fb0f5a
_mm_cvttss_si32 b0cb599aea0cde8c
_mm_cvtss_si64 1922ac6ad0473585
_mm_cvttss_si64 53334e5fd04047c3
_mm_cvtps_epi32 d6bf64dc050a3954
_mm_cvttps_epi32 988fc4aa1d92218f
_mm_movehdup_ps 0c8c59aa98b12dbb
_mm_moveldup_ps b06c97c214ed93ce
_mm_movemask_pd 101016fb419d7452
_mm_cvtsd_si32 e06412b218acdff6
_mm_cvttsd_si32 6ccfa9b129cfe721
_mm_cvtsd_si64 6f494e49f06bac2f
_mm_cvttsd_si64 438ef1180493cda4
_mm_cvtpd_epi32 07d35d2c696a6f47
_mm_cvttpd_epi32 3ed95509d0447bf4
_mm_movedup_pd 36ebaad556feb136
_mm_add_epi8 25b5acf1ca2bc5ed
_mm_add_epi16 3e0e50c4e8db8829
_mm_add_epi32 4b68e97408ce9a68
_mm_add_epi64 78883651a0c1fa4d
_mm_sub_epi8 1817698e62ae5cd4
_mm_sub_epi16 99b4a2badbab506d
_mm_sub_epi32 ec84dbbc1304ab44
_mm_sub_epi64 a747039463763121
_mm_adds_epi8 e68d3b207596e70d
_mm_adds_epi16 7c64ddb9693a6446
_mm_adds_epu8 dfb8fba56c524135
_mm_adds_epu16 827096d80318d65b
_mm_subs_epi8 2a4994f997e3be3c
_mm_subs_epi16 112d58a71f47bc59
_mm_subs_epu8 fc26e0e25f6f39f6
_mm_subs_epu16 4e900df896699dbd
_mm_madd_epi16 3409a10f6d803b5f
_mm_max_epi16 abe81bdc0ea12434
_mm_max_epu8 69a79b98982d6b62
_mm_min_epi16 d36c6d8b2da6ccd5
_mm_min_epu8 c43422ebb2c5ce21
_mm_mulhi_epi16 0acc8c493eb0b0ce
_mm_mulhi_epu16 58909fb70429cce6
_mm_mullo_epi16 965ad0803efc74e6
_mm_mul_epu32 f4912508b3ee7d65
_mm_sad_epu8 6b5c770aa3a01a57
_mm_avg_epu8 31345e06e583f79c
_mm_avg_epu16 09cd32eabe5c0573
_mm_sll_epi16 6a0f90e4a73cdcde
_mm_sll_epi32 9437fc80a0aafe15
_mm_sll_epi64 fe8ac6aedf81b516
_mm_srl_epi16 3692e51ad7a9dab9
_mm_srl_epi32 878fadf0476c9bdc
_mm_srl_epi64 6e10a957fd0296d7
_mm_sra_epi16 30b318f8a57c6bcc
_mm_sra_epi32 2a2e9557e02e573b
_mm_and_si128 a276c252d4f6e65b
_mm_andnot_si128 daf4963940914a31
_mm_or_si128 b90707323d81388f
_mm_xor_si128 6b95df6e639398c1
_mm_cmpeq_epi8 3bafe08942e67b3e
_mm_cmpeq_epi16 48a69e01f797b827
_mm_cmpeq_epi32 aaacfa07ae2a8153
_mm_cmpgt_epi8 4eb62e8587de3727
_mm_cmpgt_epi16 c85a3b15aadc2116
_mm_cmpgt_epi32 32552b0f6ab42044
_mm_cmplt_epi8 06c5bf0cd25cb8d7
_mm_cmplt_epi16 24c9c05949e5ab9f
_mm_cmplt_epi32 719339019073724c
_mm_packs_epi16 a9d88efb17361aa3
_mm_packs_epi32 819c7f1646e45711
_mm_packus_epi16 5d3c95047b69a9cf
_mm_unpackhi_epi8 03dff50e9a75a242
_mm_unpackhi_epi16 0d858313d0a0180d
_mm_unpackhi_epi32 3af51b8320a462aa
_mm_unpackhi_epi64 8b83e7d406bc910d
_mm_unpacklo_epi8 8e6834982f32c5b7
_mm_unpacklo_epi16 b610e9697103a6b2
_mm_unpacklo_epi32 da5d2491423b2271
_mm_unpacklo_epi64 c8346544952043b1
_mm_shuffle_epi8 6981aa4786857c02
_mm_hadd_epi16 7f2c4ef9b44e45cd
_mm_hadd_epi32 b66676cbb6867465
_mm_hadds_epi16 018d88e4f83171cf
_mm_hsub_epi16 1ca227cc543a6102
_mm_hsub_epi32 b99fabea6923e749
_mm_hsubs_epi16 740b42930f84f94b
_mm_maddubs_epi16 dc09e001340d509e
_mm_mulhrs_epi16 8796dc0dc5b56081
_mm_sign_epi8 b8fdebf8132eff26
_mm_sign_epi16 ea8287cd92e6acd8
_mm_sign_epi32 0c92a0d9bdda3323
_mm_max_epi8 02e192deed84d945
_mm_max_epu16 ff74337801029395
_mm_max_epi32 707d02a09738546a
_mm_max_epu32 e6b37490bed380f3
_mm_min_epi8 f6735c2314be23ac
_mm_min_epu16 f646fa1e7681b012
_mm_min_epi32 78719db94ab9f661
_mm_min_epu32 055c254aa66aa6d3
_mm_packus_epi32 3f6e08a423f4fd98
_mm_cmpeq_epi64 a03a8008f21f3b05
_mm_mul_epi32 b04dcf0835f4532d
_mm_mullo_epi32 88e2b0021d4e0c0b
_mm_testz_si128 82cc3943e2ccc042
_mm_testc_si128 758b6da336ab376d
_mm_testnzc_si128 45d5bb7ee0454b80
_mm_test_all_zeros 82cc3943e2ccc042
_mm_test_mix_ones_zeros 45d5bb7ee0454b80
_mm_cmpgt_epi64 55347fa794ff1622
_mm_movemask_epi8 0f946703a92cc224
_mm_move_epi64 e20c44537bcedfe0
_mm_cvtsi128_si32 8209cfa7ffc5e168
_mm_cvtsi128_si64 2f6804e6f5037b4c
_mm_cvtepi32_pd a6151bb14f5869d9
_mm_cvtepi32_ps 502823893378a099
_mm_abs_epi8 86f32ea99af56f04
_mm_abs_epi16 e28eb88bb4038ce3
_mm_abs_epi32 64f6b1b4bf1487ed
_mm_cvtepi8_epi16 b7b57f58ee6e50ef
_mm_cvtepi8_epi32 116dc0f468522bcc
_mm_cvtepi8_epi64 b19570abdbed75e7
_mm_cvtepi16_epi32 ce8c2b5d96993e37
_mm_cvtepi16_epi64 319d6de5fd75486a
_mm_cvtepi32_epi64 641d6088907d8d94
_mm_cvtepu8_epi16 f275c2bd36777652
_mm_cvtepu8_epi32 23254c0c0be509d7
_mm_cvtepu8_epi64 0d242283e6adc8cf
_mm_cvtepu16_epi32 ed6b94721f262dc9
_mm_cvtepu16_epi64 a74a112fbbe861ba
_mm_cvtepu32_epi64 e7df6e0bb39a7b2f
_mm_minpos_epu16 bad8c0b793b4a258
_mm_test_all_ones ac84d0e8cd43a3e1
_mm_blendv_epi8 15a44757954e3887
_mm_blendv_ps d99cda99474d8c00
_mm_blendv_pd c27c972cb53cca4b
_mm_shuffle_epi32 84a482ef11e6bb22
_mm_shufflehi_epi16 e81d814c94407e1e
_mm_shufflelo_epi16 a82f45a2c6e075b6
_mm_slli_epi16 b0f1872da83c1ab5
_mm_slli_epi32 4c569bbb6388cea5
_mm_slli_epi64 eeb5ecace69f2bfe
_mm_srli_epi16 4d6606bc32b7010e
_mm_srli_epi32 74b2454c8ea0a235
_mm_srli_epi64 e92f58c734b042bf
_mm_srai_epi16 a4c69a8ced8e97d9
_mm_srai_epi32 73c89098e5e4db1e
_mm_slli_si128 1128c77fafc69ebe
_mm_srli_si128 d01aa6e22c28feca
_mm_alignr_epi8 fc41337d96c3de22
_mm_blend_epi16 dcc459ef1c28b300
_mm_shuffle_ps a76ad7305e920481
_mm_insert_ps 0cc302bf8bd155b1
_mm_extract_epi8 8c0ba07b227f7dd8
_mm_extract_epi16 bc6cbc5c6b976b80
_mm_extract_epi32 a0c4233162b77a83
_mm_extract_epi64 588fa357bc277698
_mm_extract_ps 7feabd4448462e2d
_mm_shuffle_pd be68d065a1390cd4
_mm_blend_pd 7e255727dfd1e3a5
_mm_blend_ps fd157d3bc486b322
inserts 0624d2aca7853e9b
rounded singles 46ba4c9ef23cd304
rounded doubles 78d2d6f7bb9bda23
crc32 413465bcd385264e
mpsadbw 0d1d40513b1ee943
_mm_aesenc_si128 e538ce4da37df79e
_mm_aesenclast_si128 c035c07e0fb0e739
_mm_aesdec_si128 3d6ebc40a4909aba
_mm_aesdeclast_si128 9fb81a7121b993ee
_mm_aesimc_si128 6f7d6bba20509cb2
_mm_aeskeygenassist_si128 8764945beed0c7f7
_mm_clmulepi64_si128 9460320290f427c3";
}

fn main() {
    // (Not asked for: the program is about what the operations give, and `x02` about asking. Whatever runs these tests has
    // SSE4.2, AES and PCLMULQDQ: Rosetta, qemu, and every x86-64 processor since 2010.)
    #[cfg(target_arch = "x86_64")]
    // SAFETY: as said.
    unsafe {
        x86::all();
        let (n, all) = (x86::SAID.load(std::sync::atomic::Ordering::Relaxed), x86::WANT.lines().count());
        assert_eq!(n, all, "operations");
    }
    println!("done");
}
