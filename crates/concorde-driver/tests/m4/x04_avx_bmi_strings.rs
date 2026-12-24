// Every operation of AVX, AVX2, FMA, F16C, BMI, LZCNT and SSE4.2's strings on edge values, with all immediates or a
// choice of them, and through pointers where it goes through one. A checksum of all results for each, compared with
// those of rustc's build. Not here: what is undefined, the approximations of `rcp` and `rsqrt`, which are each processor's
// own, and the streaming stores, which are `asm!` in std.
#[cfg(target_arch = "x86_64")]
mod x86 {
    #![allow(unused_unsafe)]
    use std::arch::x86_64::*;
    use std::hint::black_box;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Values for arguments, and memory for pointers.
    pub struct Gen {
        state: u64,
        memory: &'static mut Memory,
        /// A function may have written to the memory.
        written: bool,
    }

    #[repr(align(64))]
    struct Memory([u8; 256]);

    const SINGLES: [u32; 20] = [
        0, 0x8000_0000, 0x3F80_0000, 0xBF80_0000, 0x3F00_0000, 0x3FC0_0000, 0xC020_0000, 0x4B00_0001, 0x4F00_0000, 0xCF00_0000,
        0x7F7F_FFFF, 0x7F80_0000, 0xFF80_0000, 0x7FC0_0000, 0xFFC0_1234, 0x0080_0000, 1, 0x477F_E000, 0x477F_F000, 0x3300_0001,
    ];
    const DOUBLES: [f64; 18] = [
        0.0, -0.0, 1.0, -1.0, 0.5, 1.5, -2.5, 4503599627370497.0, 2147483647.5, -2147483648.5, f64::MAX, f64::INFINITY,
        f64::NEG_INFINITY, f64::NAN, f64::MIN_POSITIVE, 5e-324, 3.4028235677973366e38, 1e-45,
    ];

    impl Gen {
        fn next(&mut self) -> u64 {
            self.state = self.state.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
            let x = self.state ^ self.state >> 29;
            x.wrapping_mul(0x9FB2_1C65_1E98_DF25) >> 7 ^ x >> 40
        }

        /// 64 bits of small elements, elements at the ends of their range, or anything.
        fn int(&mut self) -> u64 {
            let (r, s) = (self.next(), self.next());
            match self.next() % 8 {
                0 => r,
                1 => r & 0x0303_0303_0303_0303,
                2 => (0..8).fold(0, |v, k| v | [0, 1, 0x7F, 0x80, 0xFF, 0x61, 0x62, 0x20][(r >> (3 * k)) as usize & 7] << (8 * k)),
                3 => (0..4).fold(0, |v, k| v | [0, 1, 0x7FFF, 0x8000, 0xFFFF, 17, 0x8001, 2][(r >> (3 * k)) as usize & 7] << (16 * k)),
                4 => (0..2).fold(0, |v, k| v | [0, 1, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFF, 33, 5, 31][(r >> (3 * k)) as usize & 7] << (32 * k)),
                5 => [0, 1, u64::MAX, 1 << 63, u64::MAX >> 1, 64, 63, 9][r as usize & 7],
                6 => r % 70,
                _ => r & s,
            }
        }

        fn single(&mut self) -> f32 {
            let (r, s) = (self.next(), self.next());
            f32::from_bits(match r % 4 {
                0 => ((s % 4001) as f32 / 8.0 - 250.0).to_bits(),
                1 => (s as i32 as f32).to_bits(),
                _ => SINGLES[s as usize % SINGLES.len()],
            })
        }

        fn double(&mut self) -> f64 {
            let (r, s) = (self.next(), self.next());
            match r % 4 {
                0 => (s % 4001) as f64 / 8.0 - 250.0,
                1 => s as i64 as f64 / 65536.0,
                _ => DOUBLES[s as usize % DOUBLES.len()],
            }
        }

        fn singles<const N: usize>(&mut self) -> [f32; N] {
            std::array::from_fn(|_| self.single())
        }

        fn doubles<const N: usize>(&mut self) -> [f64; N] {
            std::array::from_fn(|_| self.double())
        }

        fn ints<const N: usize>(&mut self) -> [u64; N] {
            std::array::from_fn(|_| self.int())
        }

        /// The middle of the memory, new contents all around.
        fn place(&mut self, kind: u32) -> *mut u8 {
            for at in (0..256).step_by(8) {
                let v = match kind {
                    0 => self.int(),
                    4 => self.single().to_bits() as u64 | (self.single().to_bits() as u64) << 32,
                    _ => self.double().to_bits(),
                };
                self.memory.0[at..at + 8].copy_from_slice(&v.to_le_bytes());
            }
            // SAFETY: 256 bytes.
            unsafe { black_box(self.memory.0.as_mut_ptr()).add(128) }
        }
    }

    /// How a parameter gets its values.
    trait Arg {
        type T;
        fn of(g: &mut Gen) -> Self::T;
    }

    macro_rules! args {
        ($($t:ident $g:ident $make:expr;)*) => {$(impl Arg for $t {
            type T = $t;
            fn of($g: &mut Gen) -> $t {
                // SAFETY: vectors of as many bytes, for which all bits are right.
                black_box(unsafe { $make })
            }
        })*};
    }
    args! {
        __m128i g std::mem::transmute(g.ints::<2>());
        __m256i g std::mem::transmute(g.ints::<4>());
        __m128 g std::mem::transmute(g.singles::<4>());
        __m256 g std::mem::transmute(g.singles::<8>());
        __m128d g std::mem::transmute(g.doubles::<2>());
        __m256d g std::mem::transmute(g.doubles::<4>());
        f32 g g.single();
        f64 g g.double();
        i8 g g.int() as i8;
        u8 g g.int() as u8;
        i16 g g.int() as i16;
        u16 g g.int() as u16;
        i32 g if g.next() % 2 == 0 { (g.next() % 41) as i32 - 20 } else { g.int() as i32 };
        u32 g if g.next() % 2 == 0 { (g.next() % 41) as u32 } else { g.int() as u32 };
        i64 g g.int() as i64;
        u64 g if g.next() % 4 == 0 { g.next() % 80 } else { g.int() };
    }

    macro_rules! pointers {
        ($($t:ident $kind:literal;)*) => {$(
            impl Arg for *const $t {
                type T = *const $t;
                fn of(g: &mut Gen) -> *const $t {
                    g.place($kind).cast()
                }
            }
            impl Arg for *mut $t {
                type T = *mut $t;
                fn of(g: &mut Gen) -> *mut $t {
                    // (Two pointers are to two places.)
                    let p = if g.written { unsafe { black_box(g.memory.0.as_mut_ptr()).add(64) } } else { g.place($kind) };
                    g.written = true;
                    p.cast()
                }
            }
            impl Arg for &'static $t {
                type T = &'static $t;
                fn of(g: &mut Gen) -> &'static $t {
                    // SAFETY: there are 128 bytes from here on, on a boundary of 64.
                    unsafe { &*g.place($kind).cast() }
                }
            }
            impl Arg for &'static mut $t {
                type T = &'static mut $t;
                fn of(g: &mut Gen) -> &'static mut $t {
                    g.written = true;
                    // SAFETY: as above, and nobody else has it until the function is back.
                    unsafe { &mut *g.place($kind).cast() }
                }
            }
        )*};
    }
    pointers! { i32 0; i64 0; u32 0; u64 0; __m128i 0; __m256i 0; f32 4; __m128 4; f64 8; __m128d 8; }

    /// A pointer that is on no boundary.
    struct Odd<P>(P);
    impl<T: 'static> Arg for Odd<*const T>
    where
        *const T: Arg<T = *const T>,
    {
        type T = *const T;
        fn of(g: &mut Gen) -> *const T {
            <*const T as Arg>::of(g).wrapping_byte_add(3)
        }
    }
    impl<T: 'static> Arg for Odd<*mut T>
    where
        *mut T: Arg<T = *mut T>,
    {
        type T = *mut T;
        fn of(g: &mut Gen) -> *mut T {
            <*mut T as Arg>::of(g).wrapping_byte_add(3)
        }
    }

    /// Indices from -4 to 3, of 32 and 64 bits.
    struct By32;
    struct By64;
    struct By32x256;
    struct By64x256;
    macro_rules! indices {
        ($($name:ident $t:ident $lane:ident $n:literal;)*) => {$(impl Arg for $name {
            type T = $t;
            fn of(g: &mut Gen) -> $t {
                let v: [$lane; $n] = std::array::from_fn(|_| (g.next() % 8) as $lane - 4);
                // SAFETY: as many bytes.
                black_box(unsafe { std::mem::transmute(v) })
            }
        })*};
    }
    indices! { By32 __m128i i32 4; By64 __m128i i64 2; By32x256 __m256i i32 8; By64x256 __m256i i64 4; }

    /// Counts of shifts for lanes of 64 bits: up to 69, and three large ones. (Rosetta looks at the lowest byte of a count
    /// only, so that a shift by 2^32 leaves the lane as it is; on a processor of Intel's the lane becomes 0.)
    struct Count64;
    struct Count64x256;
    macro_rules! counts {
        ($($name:ident $t:ident $n:literal;)*) => {$(impl Arg for $name {
            type T = $t;
            fn of(g: &mut Gen) -> $t {
                let v: [u64; $n] = std::array::from_fn(|_| match g.next() % 80 {
                    n @ 0..70 => n,
                    n => [127, 255, u64::MAX][n as usize % 3],
                });
                // SAFETY: as many bytes.
                black_box(unsafe { std::mem::transmute(v) })
            }
        })*};
    }
    counts! { Count64 __m128i 2; Count64x256 __m256i 4; }

    /// What an operation gives, as bits. `calm`: where rustc may choose the bits of a NaN they are all the same. `low`:
    /// where the upper half is undefined.
    pub trait Bits: Copy {
        const LANE: u32 = 0;
        fn raw(self) -> [u128; 2];
    }
    macro_rules! results {
        ($($t:ident $lane:literal $v:ident $e:expr;)*) => {$(impl Bits for $t {
            const LANE: u32 = $lane;
            fn raw(self) -> [u128; 2] {
                let $v = self;
                // SAFETY: as many bytes.
                unsafe { $e }
            }
        })*};
    }
    results! {
        __m128i 0 v [std::mem::transmute(v), 0]; __m128 32 v [std::mem::transmute(v), 0]; __m128d 64 v [std::mem::transmute(v), 0];
        __m256i 0 v std::mem::transmute(v); __m256 32 v std::mem::transmute(v); __m256d 64 v std::mem::transmute(v);
        i32 0 v [v as u128, 0]; u32 0 v [v as u128, 0]; i64 0 v [v as u128, 0]; u64 0 v [v as u128, 0]; u16 0 v [v as u128, 0];
        f32 32 v [v.to_bits() as u128, 0]; f64 64 v [v.to_bits() as u128, 0];
    }
    impl Bits for () {
        fn raw(self) -> [u128; 2] {
            [0; 2]
        }
    }

    fn bits<B: Bits>(v: B) -> [u128; 2] {
        v.raw()
    }

    fn low<B: Bits>(v: B) -> [u128; 2] {
        [v.raw()[0], 0]
    }

    fn calm<B: Bits>(v: B) -> [u128; 2] {
        v.raw().map(|mut v| {
            for k in 0..128 / B::LANE {
                let at = B::LANE * k;
                match B::LANE {
                    32 if f32::from_bits((v >> at) as u32).is_nan() => v = v & !(0xFFFF_FFFF << at) | 0x7FC0_0000 << at,
                    64 if f64::from_bits((v >> at) as u64).is_nan() => v = v & !(0xFFFF_FFFF_FFFF_FFFF << at) | 0x7FF8 << (at + 48),
                    _ => {}
                }
            }
            v
        })
    }

    struct Sum(u64);

    impl Sum {
        fn add(&mut self, v: u128) {
            for half in [v as u64, (v >> 64) as u64] {
                self.0 = (self.0 ^ half).wrapping_mul(0x0000_0100_0000_01B3).rotate_left(23);
            }
        }

        #[inline(never)]
        // (One function for all operations: one for each is more code than the lowering has room for with few threads.)
        fn with(&mut self, times: u32, f: &mut dyn FnMut(&mut Gen) -> [u128; 2]) {
            static mut MEMORY: Memory = Memory([0; 256]);
            // SAFETY: one thread, and one `Gen` at a time.
            let mut g = Gen { state: self.0, memory: unsafe { &mut *(&raw mut MEMORY) }, written: false };
            for _ in 0..times {
                let r = f(&mut g);
                r.iter().for_each(|&v| self.add(v));
                if g.written {
                    g.written = false;
                    let bytes = *black_box(&g.memory.0);
                    bytes.chunks_exact(16).for_each(|c| self.add(u128::from_le_bytes(c.try_into().unwrap())));
                }
            }
        }
    }

    macro_rules! call {
        ($how:ident ($($t:ty),*) $times:literal $s:ident $f:expr) => {
            $s.with($times, &mut |g| {
                let _ = &g;
                unsafe { $how($f($(<$t as Arg>::of(g)),*)) }
            })
        };
    }
    macro_rules! ops {
        ($how:ident $args:tt: $($f:ident)*) => {$(
            let mut s = Sum(0xCBF2_9CE4_8422_2325);
            call!($how $args 100 s $f);
            said(stringify!($f), s.0);
        )*};
    }
    macro_rules! imms {
        ($how:ident $args:tt $list:tt: $($f:ident)*) => {$( imms_of!($how $args $list $f); )*};
    }
    macro_rules! imms_of {
        ($how:ident $args:tt [$($i:literal)*] $f:ident) => {
            let mut s = Sum(1);
            $( call!($how $args 12 s $f::<$i>); )*
            said(stringify!($f), s.0);
        };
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

    #[inline(never)]
    #[target_feature(enable = "avx2,fma,f16c,bmi1,bmi2,lzcnt,popcnt")]
    unsafe fn part0() {
        ops!(calm (__m256d, __m256d): _mm256_add_pd _mm256_mul_pd _mm256_addsub_pd _mm256_sub_pd _mm256_div_pd
            _mm256_hadd_pd _mm256_hsub_pd);
        ops!(calm (__m256, __m256): _mm256_add_ps _mm256_mul_ps _mm256_addsub_ps _mm256_sub_ps _mm256_div_ps
            _mm256_hadd_ps _mm256_hsub_ps);
        ops!(bits (__m256d, __m256d): _mm256_and_pd _mm256_or_pd _mm256_andnot_pd _mm256_max_pd _mm256_min_pd
            _mm256_xor_pd _mm256_unpackhi_pd _mm256_unpacklo_pd _mm256_testz_pd _mm256_testc_pd _mm256_testnzc_pd);
        ops!(bits (__m256, __m256): _mm256_and_ps _mm256_or_ps _mm256_andnot_ps _mm256_max_ps _mm256_min_ps
            _mm256_xor_ps _mm256_unpackhi_ps _mm256_unpacklo_ps _mm256_testz_ps _mm256_testc_ps _mm256_testnzc_ps);
        imms!(bits (__m256d, __m256d) [0 1 2 3 4 5 7 8 0x0F 0x10 0x11 0x1B 0x1F 0x21 0x31 0x39 0x4E 0x55 0x72 0x80
            0x88 0x93 0xB1 0xC6 0xD8 0xE4 0xF0 0xFF]:
            _mm256_shuffle_pd _mm256_permute2f128_pd);
        imms!(bits (__m256, __m256) [0 1 2 3 4 5 7 8 0x0F 0x10 0x11 0x1B 0x1F 0x21 0x31 0x39 0x4E 0x55 0x72 0x80
            0x88 0x93 0xB1 0xC6 0xD8 0xE4 0xF0 0xFF]:
            _mm256_shuffle_ps _mm256_blend_ps _mm256_permute2f128_ps);
        imms!(calm (__m256d) [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15]: _mm256_round_pd);
        ops!(calm (__m256d): _mm256_ceil_pd _mm256_floor_pd _mm256_sqrt_pd _mm256_cvtpd_ps _mm256_cvtsd_f64);
        imms!(calm (__m256) [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15]: _mm256_round_ps);
        ops!(calm (__m256): _mm256_ceil_ps _mm256_floor_ps _mm256_sqrt_ps _mm256_cvtss_f32);
        imms!(bits (__m256d, __m256d) [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15]: _mm256_blend_pd);
        ops!(bits (__m256d, __m256d, __m256d): _mm256_blendv_pd);
        ops!(bits (__m256, __m256, __m256): _mm256_blendv_ps);
    }

    #[inline(never)]
    #[target_feature(enable = "avx2,fma,f16c,bmi1,bmi2,lzcnt,popcnt")]
    unsafe fn part1() {
        imms!(calm (__m256, __m256) [0 1 2 3 4 5 7 8 0x0F 0x10 0x11 0x1B 0x1F 0x21 0x31 0x39 0x4E 0x55 0x72 0x80
            0x88 0x93 0xB1 0xC6 0xD8 0xE4 0xF0 0xFF]:
            _mm256_dp_ps);
        imms!(bits (__m128d, __m128d) [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28
            29 30 31]:
            _mm_cmp_pd _mm_cmp_sd);
        imms!(bits (__m256d, __m256d) [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28
            29 30 31]:
            _mm256_cmp_pd);
        imms!(bits (__m128, __m128) [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28
            29 30 31]:
            _mm_cmp_ps _mm_cmp_ss);
        imms!(bits (__m256, __m256) [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28
            29 30 31]:
            _mm256_cmp_ps);
        ops!(calm (__m128i): _mm256_cvtepi32_pd _mm_cvtph_ps _mm256_cvtph_ps);
        ops!(calm (__m256i): _mm256_cvtepi32_ps);
        ops!(bits (__m256): _mm256_cvtps_epi32 _mm256_cvttps_epi32 _mm256_movehdup_ps _mm256_moveldup_ps
            _mm256_movemask_ps _mm256_castps_pd _mm256_castps_si256 _mm256_castps256_ps128);
        ops!(calm (__m128): _mm256_cvtps_pd);
        ops!(bits (__m256d): _mm256_cvttpd_epi32 _mm256_cvtpd_epi32 _mm256_movedup_pd _mm256_movemask_pd
            _mm256_castpd_ps _mm256_castpd_si256 _mm256_castpd256_pd128);
        imms!(bits (__m256) [0 1]: _mm256_extractf128_ps);
        imms!(bits (__m256d) [0 1]: _mm256_extractf128_pd);
        imms!(bits (__m256i) [0 1]: _mm256_extractf128_si256 _mm256_extracti128_si256);
        imms!(bits (__m256i) [0 1 2 3 4 5 6 7]: _mm256_extract_epi32);
    }

    #[inline(never)]
    #[target_feature(enable = "avx2,fma,f16c,bmi1,bmi2,lzcnt,popcnt")]
    unsafe fn part2() {
        ops!(bits (__m256i): _mm256_cvtsi256_si32 _mm256_castsi256_ps _mm256_castsi256_pd _mm256_castsi256_si128
            _mm256_abs_epi32 _mm256_abs_epi16 _mm256_abs_epi8 _mm256_movemask_epi8);
        ops!(bits (__m256, __m256i): _mm256_permutevar_ps _mm256_permutevar8x32_ps);
        ops!(bits (__m128, __m128i): _mm_permutevar_ps);
        imms!(bits (__m256) [0 1 2 3 4 5 7 8 0x0F 0x10 0x11 0x1B 0x1F 0x21 0x31 0x39 0x4E 0x55 0x72 0x80 0x88 0x93
            0xB1 0xC6 0xD8 0xE4 0xF0 0xFF]:
            _mm256_permute_ps);
        imms!(bits (__m128) [0 1 2 3 4 5 7 8 0x0F 0x10 0x11 0x1B 0x1F 0x21 0x31 0x39 0x4E 0x55 0x72 0x80 0x88 0x93
            0xB1 0xC6 0xD8 0xE4 0xF0 0xFF]:
            _mm_permute_ps);
        ops!(bits (__m256d, __m256i): _mm256_permutevar_pd);
        ops!(bits (__m128d, __m128i): _mm_permutevar_pd);
        imms!(bits (__m256d) [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15]: _mm256_permute_pd);
        imms!(bits (__m128d) [0 1 2 3]: _mm_permute_pd);
        imms!(bits (__m256i, __m256i) [0 1 2 3 4 5 7 8 0x0F 0x10 0x11 0x1B 0x1F 0x21 0x31 0x39 0x4E 0x55 0x72 0x80
            0x88 0x93 0xB1 0xC6 0xD8 0xE4 0xF0 0xFF]:
            _mm256_permute2f128_si256 _mm256_alignr_epi8 _mm256_blend_epi32 _mm256_blend_epi16 _mm256_mpsadbw_epu8
               _mm256_permute2x128_si256);
        ops!(bits (&'static f32): _mm256_broadcast_ss _mm_broadcast_ss);
        ops!(bits (&'static f64): _mm256_broadcast_sd);
    }

    #[inline(never)]
    #[target_feature(enable = "avx2,fma,f16c,bmi1,bmi2,lzcnt,popcnt")]
    unsafe fn part3() {
        ops!(bits (&'static __m128): _mm256_broadcast_ps);
        ops!(bits (&'static __m128d): _mm256_broadcast_pd);
        imms!(bits (__m256, __m128) [0 1]: _mm256_insertf128_ps);
        imms!(bits (__m256d, __m128d) [0 1]: _mm256_insertf128_pd);
        imms!(bits (__m256i, __m128i) [0 1]: _mm256_insertf128_si256 _mm256_inserti128_si256);
        imms!(bits (__m256i, i8) [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29
            30 31]:
            _mm256_insert_epi8);
        imms!(bits (__m256i, i16) [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15]: _mm256_insert_epi16);
        imms!(bits (__m256i, i32) [0 1 2 3 4 5 6 7]: _mm256_insert_epi32);
        ops!(bits (*const f64): _mm256_load_pd);
        ops!(bits (*mut f64, __m256d): _mm256_store_pd);
        ops!(bits (*const f32): _mm256_load_ps);
        ops!(bits (*mut f32, __m256): _mm256_store_ps);
        ops!(bits (Odd<*const f64>): _mm256_loadu_pd);
        ops!(bits (Odd<*mut f64>, __m256d): _mm256_storeu_pd);
        ops!(bits (Odd<*const f32>): _mm256_loadu_ps);
        ops!(bits (Odd<*mut f32>, __m256): _mm256_storeu_ps);
        ops!(bits (*const __m256i): _mm256_load_si256);
        ops!(bits (*mut __m256i, __m256i): _mm256_store_si256);
        ops!(bits (Odd<*const __m256i>): _mm256_loadu_si256 _mm256_lddqu_si256);
        ops!(bits (Odd<*mut __m256i>, __m256i): _mm256_storeu_si256);
        ops!(bits (*const f64, __m256i): _mm256_maskload_pd);
        ops!(bits (*mut f64, __m256i, __m256d): _mm256_maskstore_pd);
        ops!(bits (*const f64, __m128i): _mm_maskload_pd);
        ops!(bits (*mut f64, __m128i, __m128d): _mm_maskstore_pd);
        ops!(bits (*const f32, __m256i): _mm256_maskload_ps);
        ops!(bits (*mut f32, __m256i, __m256): _mm256_maskstore_ps);
        ops!(bits (*const f32, __m128i): _mm_maskload_ps);
        ops!(bits (*mut f32, __m128i, __m128): _mm_maskstore_ps);
        ops!(bits (__m256i, __m256i): _mm256_testz_si256 _mm256_testc_si256 _mm256_testnzc_si256 _mm256_add_epi64
            _mm256_add_epi32 _mm256_add_epi16 _mm256_add_epi8 _mm256_adds_epi8 _mm256_adds_epi16 _mm256_adds_epu8
            _mm256_adds_epu16 _mm256_and_si256 _mm256_andnot_si256 _mm256_avg_epu16 _mm256_avg_epu8
            _mm256_cmpeq_epi64 _mm256_cmpeq_epi32 _mm256_cmpeq_epi16 _mm256_cmpeq_epi8 _mm256_cmpgt_epi64
            _mm256_cmpgt_epi32 _mm256_cmpgt_epi16 _mm256_cmpgt_epi8 _mm256_hadd_epi16 _mm256_hadd_epi32
            _mm256_hadds_epi16 _mm256_hsub_epi16 _mm256_hsub_epi32 _mm256_hsubs_epi16 _mm256_madd_epi16
            _mm256_maddubs_epi16 _mm256_max_epi16 _mm256_max_epi32 _mm256_max_epi8 _mm256_max_epu16 _mm256_max_epu32
            _mm256_max_epu8 _mm256_min_epi16 _mm256_min_epi32 _mm256_min_epi8 _mm256_min_epu16 _mm256_min_epu32
            _mm256_min_epu8 _mm256_mul_epi32 _mm256_mul_epu32 _mm256_mulhi_epi16 _mm256_mulhi_epu16
            _mm256_mullo_epi16 _mm256_mullo_epi32 _mm256_mulhrs_epi16 _mm256_or_si256 _mm256_packs_epi16
            _mm256_packs_epi32 _mm256_packus_epi16 _mm256_packus_epi32 _mm256_permutevar8x32_epi32 _mm256_sad_epu8
            _mm256_shuffle_epi8 _mm256_sign_epi16 _mm256_sign_epi32 _mm256_sign_epi8 _mm256_sllv_epi32
            _mm256_srav_epi32 _mm256_srlv_epi32 _mm256_sub_epi16 _mm256_sub_epi32 _mm256_sub_epi64 _mm256_sub_epi8
            _mm256_subs_epi16 _mm256_subs_epi8 _mm256_subs_epu16 _mm256_subs_epu8 _mm256_unpackhi_epi8
            _mm256_unpacklo_epi8 _mm256_unpackhi_epi16 _mm256_unpacklo_epi16 _mm256_unpackhi_epi32
            _mm256_unpacklo_epi32 _mm256_unpackhi_epi64 _mm256_unpacklo_epi64 _mm256_xor_si256);
        ops!(bits (__m128d, __m128d): _mm_testz_pd _mm_testc_pd _mm_testnzc_pd _mm256_set_m128d _mm256_setr_m128d);
        ops!(bits (__m128, __m128): _mm_testz_ps _mm_testc_ps _mm_testnzc_ps _mm256_set_m128 _mm256_setr_m128);
        ops!(bits (): _mm256_setzero_pd _mm256_setzero_ps _mm256_setzero_si256);
        ops!(bits (f64, f64, f64, f64): _mm256_set_pd _mm256_setr_pd);
        ops!(bits (f32, f32, f32, f32, f32, f32, f32, f32): _mm256_set_ps _mm256_setr_ps);
        ops!(bits (i8, i8, i8, i8, i8, i8, i8, i8, i8, i8, i8, i8, i8, i8, i8, i8, i8, i8, i8, i8, i8, i8, i8, i8,
            i8, i8, i8, i8, i8, i8, i8, i8):
            _mm256_set_epi8 _mm256_setr_epi8);
        ops!(bits (i16, i16, i16, i16, i16, i16, i16, i16, i16, i16, i16, i16, i16, i16, i16, i16): _mm256_set_epi16
            _mm256_setr_epi16);
        ops!(bits (i32, i32, i32, i32, i32, i32, i32, i32): _mm256_set_epi32 _mm256_setr_epi32);
        ops!(bits (i64, i64, i64, i64): _mm256_set_epi64x _mm256_setr_epi64x);
        ops!(bits (f64): _mm256_set1_pd);
        ops!(bits (f32): _mm256_set1_ps);
        ops!(bits (i8): _mm256_set1_epi8);
        ops!(bits (i16): _mm256_set1_epi16);
        ops!(bits (i32): _mm256_set1_epi32 _popcnt32);
        ops!(bits (i64): _mm256_set1_epi64x _popcnt64);
        ops!(low (__m128): _mm256_castps128_ps256);
        ops!(low (__m128d): _mm256_castpd128_pd256);
        ops!(low (__m128i): _mm256_castsi128_si256 _mm_broadcastsi128_si256 _mm256_broadcastsi128_si256);
        ops!(bits (__m128): _mm256_zextps128_ps256 _mm_broadcastss_ps _mm256_broadcastss_ps);
        ops!(bits (__m128i): _mm256_zextsi128_si256 _mm_broadcastb_epi8 _mm256_broadcastb_epi8 _mm_broadcastd_epi32
            _mm256_broadcastd_epi32 _mm_broadcastq_epi64 _mm256_broadcastq_epi64 _mm_broadcastw_epi16
            _mm256_broadcastw_epi16 _mm256_cvtepi16_epi32 _mm256_cvtepi16_epi64 _mm256_cvtepi32_epi64
            _mm256_cvtepi8_epi16 _mm256_cvtepi8_epi32 _mm256_cvtepi8_epi64 _mm256_cvtepu16_epi32
            _mm256_cvtepu16_epi64 _mm256_cvtepu32_epi64 _mm256_cvtepu8_epi16 _mm256_cvtepu8_epi32
            _mm256_cvtepu8_epi64);
        ops!(bits (__m128d): _mm256_zextpd128_pd256 _mm_broadcastsd_pd _mm256_broadcastsd_pd);
        ops!(bits (__m128i, __m128i): _mm256_set_m128i _mm256_setr_m128i _mm_sllv_epi32 _mm_srav_epi32
            _mm_srlv_epi32 _mm_cmpgt_epi64);
        ops!(bits (Odd<*const f32>, Odd<*const f32>): _mm256_loadu2_m128);
        ops!(bits (Odd<*const f64>, Odd<*const f64>): _mm256_loadu2_m128d);
        ops!(bits (Odd<*const __m128i>, Odd<*const __m128i>): _mm256_loadu2_m128i);
        ops!(bits (Odd<*mut f32>, Odd<*mut f32>, __m256): _mm256_storeu2_m128);
        ops!(bits (Odd<*mut f64>, Odd<*mut f64>, __m256d): _mm256_storeu2_m128d);
        ops!(bits (Odd<*mut __m128i>, Odd<*mut __m128i>, __m256i): _mm256_storeu2_m128i);
    }

    #[inline(never)]
    #[target_feature(enable = "avx2,fma,f16c,bmi1,bmi2,lzcnt,popcnt")]
    unsafe fn part4() {
        imms!(bits (__m128i, __m128i) [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15]: _mm_blend_epi32);
        ops!(bits (__m256i, __m256i, __m256i): _mm256_blendv_epi8);
        imms!(bits (*const i32, By32) [1 2 4 8]: _mm_i32gather_epi32);
        imms!(bits (__m128i, *const i32, By32, __m128i) [1 2 4 8]: _mm_mask_i32gather_epi32);
        imms!(bits (*const i32, By32x256) [1 2 4 8]: _mm256_i32gather_epi32);
        imms!(bits (__m256i, *const i32, By32x256, __m256i) [1 2 4 8]: _mm256_mask_i32gather_epi32);
        imms!(bits (*const f32, By32) [1 2 4 8]: _mm_i32gather_ps);
        imms!(bits (__m128, *const f32, By32, __m128) [1 2 4 8]: _mm_mask_i32gather_ps);
        imms!(bits (*const f32, By32x256) [1 2 4 8]: _mm256_i32gather_ps);
        imms!(bits (__m256, *const f32, By32x256, __m256) [1 2 4 8]: _mm256_mask_i32gather_ps);
        imms!(bits (*const i64, By32) [1 2 4 8]: _mm_i32gather_epi64 _mm256_i32gather_epi64);
        imms!(bits (__m128i, *const i64, By32, __m128i) [1 2 4 8]: _mm_mask_i32gather_epi64);
        imms!(bits (__m256i, *const i64, By32, __m256i) [1 2 4 8]: _mm256_mask_i32gather_epi64);
        imms!(bits (*const f64, By32) [1 2 4 8]: _mm_i32gather_pd _mm256_i32gather_pd);
        imms!(bits (__m128d, *const f64, By32, __m128d) [1 2 4 8]: _mm_mask_i32gather_pd);
        imms!(bits (__m256d, *const f64, By32, __m256d) [1 2 4 8]: _mm256_mask_i32gather_pd);
        imms!(bits (*const i32, By64) [1 2 4 8]: _mm_i64gather_epi32);
        imms!(bits (__m128i, *const i32, By64, __m128i) [1 2 4 8]: _mm_mask_i64gather_epi32);
        imms!(bits (*const i32, By64x256) [1 2 4 8]: _mm256_i64gather_epi32);
        imms!(bits (__m128i, *const i32, By64x256, __m128i) [1 2 4 8]: _mm256_mask_i64gather_epi32);
        imms!(bits (*const f32, By64) [1 2 4 8]: _mm_i64gather_ps);
        imms!(bits (__m128, *const f32, By64, __m128) [1 2 4 8]: _mm_mask_i64gather_ps);
        imms!(bits (*const f32, By64x256) [1 2 4 8]: _mm256_i64gather_ps);
        imms!(bits (__m128, *const f32, By64x256, __m128) [1 2 4 8]: _mm256_mask_i64gather_ps);
        imms!(bits (*const i64, By64) [1 2 4 8]: _mm_i64gather_epi64);
        imms!(bits (__m128i, *const i64, By64, __m128i) [1 2 4 8]: _mm_mask_i64gather_epi64);
        imms!(bits (*const i64, By64x256) [1 2 4 8]: _mm256_i64gather_epi64);
        imms!(bits (__m256i, *const i64, By64x256, __m256i) [1 2 4 8]: _mm256_mask_i64gather_epi64);
        imms!(bits (*const f64, By64) [1 2 4 8]: _mm_i64gather_pd);
        imms!(bits (__m128d, *const f64, By64, __m128d) [1 2 4 8]: _mm_mask_i64gather_pd);
        imms!(bits (*const f64, By64x256) [1 2 4 8]: _mm256_i64gather_pd);
        imms!(bits (__m256d, *const f64, By64x256, __m256d) [1 2 4 8]: _mm256_mask_i64gather_pd);
        ops!(bits (*const i32, __m128i): _mm_maskload_epi32);
        ops!(bits (*const i32, __m256i): _mm256_maskload_epi32);
        ops!(bits (*const i64, __m128i): _mm_maskload_epi64);
        ops!(bits (*const i64, __m256i): _mm256_maskload_epi64);
        ops!(bits (*mut i32, __m128i, __m128i): _mm_maskstore_epi32);
        ops!(bits (*mut i32, __m256i, __m256i): _mm256_maskstore_epi32);
        ops!(bits (*mut i64, __m128i, __m128i): _mm_maskstore_epi64);
        ops!(bits (*mut i64, __m256i, __m256i): _mm256_maskstore_epi64);
    }

    #[inline(never)]
    #[target_feature(enable = "avx2,fma,f16c,bmi1,bmi2,lzcnt,popcnt")]
    unsafe fn part5() {
        imms!(bits (__m256i) [0 1 2 3 4 5 7 8 0x0F 0x10 0x11 0x1B 0x1F 0x21 0x31 0x39 0x4E 0x55 0x72 0x80 0x88 0x93
            0xB1 0xC6 0xD8 0xE4 0xF0 0xFF]:
            _mm256_permute4x64_epi64 _mm256_shuffle_epi32 _mm256_shufflehi_epi16 _mm256_shufflelo_epi16
               _mm256_slli_epi16 _mm256_slli_epi32 _mm256_slli_epi64 _mm256_slli_si256 _mm256_bslli_epi128
               _mm256_srai_epi16 _mm256_srai_epi32 _mm256_srli_si256 _mm256_bsrli_epi128 _mm256_srli_epi16
               _mm256_srli_epi32 _mm256_srli_epi64);
    }

    #[inline(never)]
    #[target_feature(enable = "avx2,fma,f16c,bmi1,bmi2,lzcnt,popcnt")]
    unsafe fn part6() {
        imms!(bits (__m256d) [0 1 2 3 4 5 7 8 0x0F 0x10 0x11 0x1B 0x1F 0x21 0x31 0x39 0x4E 0x55 0x72 0x80 0x88 0x93
            0xB1 0xC6 0xD8 0xE4 0xF0 0xFF]:
            _mm256_permute4x64_pd);
        ops!(bits (__m256i, __m128i): _mm256_sll_epi16 _mm256_sll_epi32 _mm256_sll_epi64 _mm256_sra_epi16
            _mm256_sra_epi32 _mm256_srl_epi16 _mm256_srl_epi32 _mm256_srl_epi64);
        ops!(bits (__m128i, Count64): _mm_sllv_epi64 _mm_srlv_epi64);
        ops!(bits (__m256i, Count64x256): _mm256_sllv_epi64 _mm256_srlv_epi64);
        imms!(bits (__m256i) [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30
            31]:
            _mm256_extract_epi8);
        imms!(bits (__m256i) [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15]: _mm256_extract_epi16);
        ops!(calm (__m128d, __m128d, __m128d): _mm_fmadd_pd _mm_fmadd_sd _mm_fmaddsub_pd _mm_fmsub_pd _mm_fmsub_sd
            _mm_fmsubadd_pd _mm_fnmadd_pd _mm_fnmadd_sd _mm_fnmsub_pd _mm_fnmsub_sd);
        ops!(calm (__m256d, __m256d, __m256d): _mm256_fmadd_pd _mm256_fmaddsub_pd _mm256_fmsub_pd _mm256_fmsubadd_pd
            _mm256_fnmadd_pd _mm256_fnmsub_pd);
        ops!(calm (__m128, __m128, __m128): _mm_fmadd_ps _mm_fmadd_ss _mm_fmaddsub_ps _mm_fmsub_ps _mm_fmsub_ss
            _mm_fmsubadd_ps _mm_fnmadd_ps _mm_fnmadd_ss _mm_fnmsub_ps _mm_fnmsub_ss);
        ops!(calm (__m256, __m256, __m256): _mm256_fmadd_ps _mm256_fmaddsub_ps _mm256_fmsub_ps _mm256_fmsubadd_ps
            _mm256_fnmadd_ps _mm256_fnmsub_ps);
        imms!(bits (__m128) [0 1 2 3 4]: _mm_cvtps_ph);
        imms!(bits (__m256) [0 1 2 3 4]: _mm256_cvtps_ph);
        ops!(bits (u32, u32, u32): _bextr_u32);
        ops!(bits (u32, u32): _bextr2_u32 _andn_u32 _bzhi_u32 _pdep_u32 _pext_u32 _mm_crc32_u32);
        ops!(bits (u32): _blsi_u32 _blsmsk_u32 _blsr_u32 _tzcnt_u32 _mm_tzcnt_32 _lzcnt_u32);
        ops!(bits (u16): _tzcnt_u16);
        ops!(bits (u32, u32, &'static mut u32): _mulx_u32);
        imms!(bits (__m128i, __m128i) [0 65 2 67 68 5 70 7 8 73 10 75 76 13 78 15 80 17 82 19 20 85 22 87 88 25 90
            27 28 93 30 95 32 97 34 99 100 37 102 39 40 105 42 107 108 45 110 47 112 49 114 51 52 117 54 119 120 57
            122 59 60 125 62 127]:
            _mm_cmpistrm);
    }

    #[inline(never)]
    #[target_feature(enable = "avx2,fma,f16c,bmi1,bmi2,lzcnt,popcnt")]
    unsafe fn part7() {
        imms!(bits (__m128i, __m128i) [0 65 2 67 68 5 70 7 8 73 10 75 76 13 78 15 80 17 82 19 20 85 22 87 88 25 90
            27 28 93 30 95 32 97 34 99 100 37 102 39 40 105 42 107 108 45 110 47 112 49 114 51 52 117 54 119 120 57
            122 59 60 125 62 127 64 68 72 76]:
            _mm_cmpistri);
        imms!(bits (__m128i, __m128i) [0 1 2 19 20 37 38 55 56 57 10 11 28 29 46 47]: _mm_cmpistrz _mm_cmpistrc
            _mm_cmpistrs _mm_cmpistro _mm_cmpistra);
        imms!(bits (__m128i, i32, __m128i, i32) [0 65 2 67 68 5 70 7 8 73 10 75 76 13 78 15 80 17 82 19 20 85 22 87
            88 25 90 27 28 93 30 95 32 97 34 99 100 37 102 39 40 105 42 107 108 45 110 47 112 49 114 51 52 117 54
            119 120 57 122 59 60 125 62 127]:
            _mm_cmpestrm);
    }

    #[inline(never)]
    #[target_feature(enable = "avx2,fma,f16c,bmi1,bmi2,lzcnt,popcnt")]
    unsafe fn part8() {
        imms!(bits (__m128i, i32, __m128i, i32) [0 65 2 67 68 5 70 7 8 73 10 75 76 13 78 15 80 17 82 19 20 85 22 87
            88 25 90 27 28 93 30 95 32 97 34 99 100 37 102 39 40 105 42 107 108 45 110 47 112 49 114 51 52 117 54
            119 120 57 122 59 60 125 62 127 64 68 72 76]:
            _mm_cmpestri);
        imms!(bits (__m128i, i32, __m128i, i32) [0 1 2 19 20 37 38 55 56 57 10 11 28 29 46 47]: _mm_cmpestrz
            _mm_cmpestrc _mm_cmpestrs _mm_cmpestro _mm_cmpestra);
        ops!(bits (u32, u8): _mm_crc32_u8);
        ops!(bits (u32, u16): _mm_crc32_u16);
        imms!(bits (__m256i, i64) [0 1 2 3]: _mm256_insert_epi64);
        imms!(bits (__m256i) [0 1 2 3]: _mm256_extract_epi64);
        ops!(bits (u64, u32, u32): _bextr_u64);
        ops!(bits (u64, u64): _bextr2_u64 _andn_u64 _pdep_u64 _pext_u64 _mm_crc32_u64);
        ops!(bits (u64): _blsi_u64 _blsmsk_u64 _blsr_u64 _tzcnt_u64 _mm_tzcnt_64 _lzcnt_u64);
        ops!(bits (u64, u64, &'static mut u64): _mulx_u64);
        ops!(bits (u64, u32): _bzhi_u64);
    }

    pub fn all() {
        // SAFETY: whoever calls this says so.
        unsafe {
            part0();
            part1();
            part2();
            part3();
            part4();
            part5();
            part6();
            part7();
            part8();
        }
    }

    /// What rustc 1.99.1's build for x86_64-apple-darwin says. (The tests compare with rustc's build for an ARM Mac, which
    /// has none of these operations and says only `done`.)
    #[rustfmt::skip]
    pub const WANT: &str = "\
_mm256_add_pd c3748a1af73a0a89
_mm256_mul_pd 46b7d50b7654f8a1
_mm256_addsub_pd c0babd2889daf581
_mm256_sub_pd 4c3ccf35bd09b8f4
_mm256_div_pd d079f50357a68bd6
_mm256_hadd_pd ef2b2e9cdaa1fa9c
_mm256_hsub_pd 4f36e4eeb0414d9e
_mm256_add_ps b90a2b50507ad483
_mm256_mul_ps 412adec1d8666e3b
_mm256_addsub_ps 50310671850b9722
_mm256_sub_ps 6506edba6b07c4ae
_mm256_div_ps 070d49f179227b35
_mm256_hadd_ps be6c71c9517cf28c
_mm256_hsub_ps 81df1a614d7e8332
_mm256_and_pd e347baf822e35086
_mm256_or_pd fbaf8054178b8f93
_mm256_andnot_pd f671d0da0a0003c5
_mm256_max_pd ca4384ef5be15fdc
_mm256_min_pd 581f64aa7cb0cec4
_mm256_xor_pd 858dfdf32e6f09c5
_mm256_unpackhi_pd 634d7dedd1026761
_mm256_unpacklo_pd 04e1db2b0a21a0db
_mm256_testz_pd 95a8685f33d4eeef
_mm256_testc_pd 90b6c35c63d092a5
_mm256_testnzc_pd 5d0d76113a6b1905
_mm256_and_ps b2765eaef69f21e4
_mm256_or_ps a5f52a9386bc1557
_mm256_andnot_ps dc180b2e5d7226d9
_mm256_max_ps 7278ae16ddabe877
_mm256_min_ps 7c8ecf74b1b770db
_mm256_xor_ps 17e115e5bc610381
_mm256_unpackhi_ps c42c90c4cdeca046
_mm256_unpacklo_ps aded47d76da4d66c
_mm256_testz_ps ffc2960318946ddc
_mm256_testc_ps c6c12892250ae211
_mm256_testnzc_ps 28823ed423282d73
_mm256_shuffle_pd d18da4a850f82eff
_mm256_permute2f128_pd e6d121689a6d3cc4
_mm256_shuffle_ps 9d34beab7446f27c
_mm256_blend_ps 44af6fbe3106a16b
_mm256_permute2f128_ps fc8d30bb06a1376b
_mm256_round_pd bbfaede413eda528
_mm256_ceil_pd 4d721102578996ce
_mm256_floor_pd 7192ee4248d4709b
_mm256_sqrt_pd de079f6b8ffe17cb
_mm256_cvtpd_ps 590450468c887052
_mm256_cvtsd_f64 e9cdbfa31264b2c4
_mm256_round_ps b9ed6341d1669ed4
_mm256_ceil_ps 09735673ded18b0c
_mm256_floor_ps d99368e35085ed9e
_mm256_sqrt_ps 3652188724c4a21a
_mm256_cvtss_f32 21706338a336c59d
_mm256_blend_pd b51477f931f882a1
_mm256_blendv_pd 1758817ae2855449
_mm256_blendv_ps f07256abd6651112
_mm256_dp_ps 15808b143126412f
_mm_cmp_pd f7ce63c82250b3ce
_mm_cmp_sd b5c821718f7430d1
_mm256_cmp_pd daeda7f49f0e4ee1
_mm_cmp_ps b185be5f6ffb4a3d
_mm_cmp_ss 134126c28bf794fe
_mm256_cmp_ps 30468c206d8dc355
_mm256_cvtepi32_pd 5a86b572007b81af
_mm_cvtph_ps 44fff210924f04fc
_mm256_cvtph_ps 437e58b519e4043a
_mm256_cvtepi32_ps 09f1cc6f7fb4be63
_mm256_cvtps_epi32 ba219b61296d155e
_mm256_cvttps_epi32 b38d37a857291364
_mm256_movehdup_ps be4150df8ac6a5e2
_mm256_moveldup_ps 656b15ff5ab8df36
_mm256_movemask_ps d69ee4e723e65ceb
_mm256_castps_pd b4cf08da9b49e4de
_mm256_castps_si256 b4cf08da9b49e4de
_mm256_castps256_ps128 8755093d270bbbbd
_mm256_cvtps_pd 71781b71f7a235bb
_mm256_cvttpd_epi32 b71a0558c4082ed1
_mm256_cvtpd_epi32 3c855d7d40352663
_mm256_movedup_pd b1c9ccca4d17f295
_mm256_movemask_pd ab3e7a21ec692cc7
_mm256_castpd_ps db567bd4f096454f
_mm256_castpd_si256 db567bd4f096454f
_mm256_castpd256_pd128 0c393a16e4c9ca21
_mm256_extractf128_ps 1408d011aaa7ca67
_mm256_extractf128_pd 091fc5d58a9792a5
_mm256_extractf128_si256 2407f0d5af3b9bfd
_mm256_extracti128_si256 2407f0d5af3b9bfd
_mm256_extract_epi32 a9d8536a040010ae
_mm256_cvtsi256_si32 cc7a74d3d0d08219
_mm256_castsi256_ps 96a29f7b29ce05d6
_mm256_castsi256_pd 96a29f7b29ce05d6
_mm256_castsi256_si128 7d7a0f703e921935
_mm256_abs_epi32 d3b187513f32f30c
_mm256_abs_epi16 2317affed7ecb31d
_mm256_abs_epi8 8e17fafdfbd20a4c
_mm256_movemask_epi8 621a41a173eb8b79
_mm256_permutevar_ps 215545534fed1fba
_mm256_permutevar8x32_ps 491d8cf5f69b2f7c
_mm_permutevar_ps 473a6714798810dd
_mm256_permute_ps 68743de9a8ac7300
_mm_permute_ps 277532f68d3970bf
_mm256_permutevar_pd 31c9874dcb815d8d
_mm_permutevar_pd f888e2970918d2ac
_mm256_permute_pd 8289900d69748af7
_mm_permute_pd 16806f3a4d5cfe2a
_mm256_permute2f128_si256 94dd6b2f76951e40
_mm256_alignr_epi8 4dbddbde9741d20e
_mm256_blend_epi32 4f033b202fab3c4e
_mm256_blend_epi16 2373cc6a763d212e
_mm256_mpsadbw_epu8 8f4b86236640f2ed
_mm256_permute2x128_si256 94dd6b2f76951e40
_mm256_broadcast_ss ffd185fbfe9bb357
_mm_broadcast_ss fbebc4c54c31bb8d
_mm256_broadcast_sd daf764427496a19c
_mm256_broadcast_ps 4dcbe7fed4b84285
_mm256_broadcast_pd f517a0aaf6f8fc56
_mm256_insertf128_ps 98f782ac8868a7e9
_mm256_insertf128_pd 6ee7c71c302569ba
_mm256_insertf128_si256 1da82e525b7105d7
_mm256_inserti128_si256 1da82e525b7105d7
_mm256_insert_epi8 bbb032d7b899c572
_mm256_insert_epi16 805c238180862650
_mm256_insert_epi32 93ea69e2d1c168be
_mm256_load_pd d747e1a166efe8b2
_mm256_store_pd 460811657c6392c2
_mm256_load_ps 110ae6170df9eca7
_mm256_store_ps d97bc922bbedc571
_mm256_loadu_pd a37332b557162062
_mm256_storeu_pd 80fe4032f9d4fae6
_mm256_loadu_ps 3dcad7158dfe3fb1
_mm256_storeu_ps 351d831d3fb1ff80
_mm256_load_si256 587fcb2d5190d28f
_mm256_store_si256 264e4766334fa4f5
_mm256_loadu_si256 c5b633c93da7c7c7
_mm256_lddqu_si256 c5b633c93da7c7c7
_mm256_storeu_si256 86a996524754172d
_mm256_maskload_pd 257a0a2d893f7972
_mm256_maskstore_pd 072c81314033ded0
_mm_maskload_pd 5ee748a47c01fa2e
_mm_maskstore_pd c06a845873cd509c
_mm256_maskload_ps 9e9c8fa32afa6fa7
_mm256_maskstore_ps 6b4485d2caff6df7
_mm_maskload_ps 964e4099467a36f1
_mm_maskstore_ps 1139178c766bcd12
_mm256_testz_si256 3cb4e9eb6df2346a
_mm256_testc_si256 3cb4e9eb6df2346a
_mm256_testnzc_si256 8359064daab4c4ce
_mm256_add_epi64 4f3916cc3394eb8d
_mm256_add_epi32 eec3118b600461dc
_mm256_add_epi16 d132338e1838fa93
_mm256_add_epi8 61c7a0ae28c399e1
_mm256_adds_epi8 4d5fd3d51b9fadbe
_mm256_adds_epi16 49f6a5a3c90c84be
_mm256_adds_epu8 ce4546994d8be206
_mm256_adds_epu16 3e4b651f8ec30203
_mm256_and_si256 0629599532c0b48f
_mm256_andnot_si256 0c365695bfbd356c
_mm256_avg_epu16 9945f6390a9d2533
_mm256_avg_epu8 2e909f9639321e26
_mm256_cmpeq_epi64 3cb4e9eb6df2346a
_mm256_cmpeq_epi32 2eaf2b98e205fd65
_mm256_cmpeq_epi16 dce532cc9d0faf37
_mm256_cmpeq_epi8 245a73d7972096ce
_mm256_cmpgt_epi64 ea6bd53d26accb7d
_mm256_cmpgt_epi32 43d414e1cb70fcad
_mm256_cmpgt_epi16 689d9387f992b98c
_mm256_cmpgt_epi8 862728612519ba24
_mm256_hadd_epi16 81c301fc15d79224
_mm256_hadd_epi32 f79ae55f51a0e512
_mm256_hadds_epi16 6d8354294c93047e
_mm256_hsub_epi16 077295014bbd385d
_mm256_hsub_epi32 1e53980df9776dd5
_mm256_hsubs_epi16 e493b7c4148e5992
_mm256_madd_epi16 d23a5ea6e761ecb3
_mm256_maddubs_epi16 895afdc5fd42873f
_mm256_max_epi16 2a3923dc762ebc39
_mm256_max_epi32 f8c95744c8067152
_mm256_max_epi8 ed2c7bdb5b5d5338
_mm256_max_epu16 be8e58fa65df7904
_mm256_max_epu32 d6bee63600b2a443
_mm256_max_epu8 daa4b4e21c94c608
_mm256_min_epi16 d5ea26d953f2e1ec
_mm256_min_epi32 089a8356922290be
_mm256_min_epi8 eb2cdccaaff302a4
_mm256_min_epu16 4b032ecd709b9da2
_mm256_min_epu32 1a2590e9b9257408
_mm256_min_epu8 16b2ef4cfc97dcdc
_mm256_mul_epi32 c8d47c6ac5115f48
_mm256_mul_epu32 f1bbce144fd38bfc
_mm256_mulhi_epi16 31cc4402fbede454
_mm256_mulhi_epu16 deeb982a7a7d2157
_mm256_mullo_epi16 71da4a1c3e07e70b
_mm256_mullo_epi32 3b6a3949940a134a
_mm256_mulhrs_epi16 7875a104d01ef536
_mm256_or_si256 5cf9e86fb129cbd7
_mm256_packs_epi16 1cefc894046c810b
_mm256_packs_epi32 37271ba7f79a81b7
_mm256_packus_epi16 f556d201a4973c11
_mm256_packus_epi32 371e844f46534d44
_mm256_permutevar8x32_epi32 acc85170cdcef845
_mm256_sad_epu8 29746339ad960f7a
_mm256_shuffle_epi8 48799d2beabca9b2
_mm256_sign_epi16 da571e61fa7926c7
_mm256_sign_epi32 dc409f3096cd3e5c
_mm256_sign_epi8 b12028bca4784ef4
_mm256_sllv_epi32 164218864440d43f
_mm256_srav_epi32 a491eaf384ba8939
_mm256_srlv_epi32 b4d1147bf824a58d
_mm256_sub_epi16 efef3356501094c8
_mm256_sub_epi32 607178e2850bd7a1
_mm256_sub_epi64 3c4feff53aa915c9
_mm256_sub_epi8 c55a7628505c14ee
_mm256_subs_epi16 6448b28b20ac1f53
_mm256_subs_epi8 b2bccce79fc409d5
_mm256_subs_epu16 7cc44cfe700fcd8f
_mm256_subs_epu8 c5785d3643ab507c
_mm256_unpackhi_epi8 6a6ce10ce7877aa0
_mm256_unpacklo_epi8 c88594708829f5df
_mm256_unpackhi_epi16 8b6817b25693b881
_mm256_unpacklo_epi16 b454f1089f7baa6b
_mm256_unpackhi_epi32 f2a41abbaae4654e
_mm256_unpacklo_epi32 c0080f50b682f7c4
_mm256_unpackhi_epi64 1914c8098adc205c
_mm256_unpacklo_epi64 d7047cf500694ce9
_mm256_xor_si256 9a7522f94e26c978
_mm_testz_pd 08585de19663d135
_mm_testc_pd eccd6bc1ad92f193
_mm_testnzc_pd 3cb4e9eb6df2346a
_mm256_set_m128d bacbfcf8c44368c1
_mm256_setr_m128d db567bd4f096454f
_mm_testz_ps 67c82f7b7614b092
_mm_testc_ps 23d27ae01555fd47
_mm_testnzc_ps 325fa4bece9dbc65
_mm256_set_m128 51b71624e46cbce7
_mm256_setr_m128 b4cf08da9b49e4de
_mm256_setzero_pd 3cb4e9eb6df2346a
_mm256_setzero_ps 3cb4e9eb6df2346a
_mm256_setzero_si256 3cb4e9eb6df2346a
_mm256_set_pd 46ec26f6edbe479f
_mm256_setr_pd db567bd4f096454f
_mm256_set_ps dd27ba66a0b4a2f0
_mm256_setr_ps b4cf08da9b49e4de
_mm256_set_epi8 ab1b904089fe57c8
_mm256_setr_epi8 bbd1c8f2fc09ef9a
_mm256_set_epi16 489b04bbeeed6fba
_mm256_setr_epi16 59eebd81deeda4ad
_mm256_set_epi32 a5ec97cbe5715507
_mm256_setr_epi32 583734b0bd47441e
_mm256_set_epi64x a650235a456c61f2
_mm256_setr_epi64x 96a29f7b29ce05d6
_mm256_set1_pd da639761fbc67f38
_mm256_set1_ps b7abfd233a268244
_mm256_set1_epi8 38c65d6fdb327826
_mm256_set1_epi16 7b98f6a3afd0e843
_mm256_set1_epi32 84058e4842308ebb
_popcnt32 e7b5b846cb47f246
_mm256_set1_epi64x 8a75edb94ce38699
_popcnt64 6437edf7f42d6656
_mm256_castps128_ps256 c4782d1074945d22
_mm256_castpd128_pd256 83d7bbed6ca46e53
_mm256_castsi128_si256 77a1c50873597a53
_mm_broadcastsi128_si256 77a1c50873597a53
_mm256_broadcastsi128_si256 77a1c50873597a53
_mm256_zextps128_ps256 c4782d1074945d22
_mm_broadcastss_ps b21f6743a57de5d0
_mm256_broadcastss_ps c81a1dbc180a6c3f
_mm256_zextsi128_si256 77a1c50873597a53
_mm_broadcastb_epi8 24afc259091fcdc4
_mm256_broadcastb_epi8 bda06a47b48352cc
_mm_broadcastd_epi32 74e6011fa4c01889
_mm256_broadcastd_epi32 c97fe7f3c174022b
_mm_broadcastq_epi64 63fc04d638d6edd2
_mm256_broadcastq_epi64 4796bbe0738a7932
_mm_broadcastw_epi16 0070790def0fba0b
_mm256_broadcastw_epi16 2a88079d02b79ea2
_mm256_cvtepi16_epi32 756b5f84bde92d29
_mm256_cvtepi16_epi64 1ae879e4c9f1faf6
_mm256_cvtepi32_epi64 0a5a8fa9cfd5a076
_mm256_cvtepi8_epi16 8bacbe8b878ac0d2
_mm256_cvtepi8_epi32 7b2603e18c4b695f
_mm256_cvtepi8_epi64 0297824a5f7378a1
_mm256_cvtepu16_epi32 89f2db3951559b8b
_mm256_cvtepu16_epi64 f07c46a07e057001
_mm256_cvtepu32_epi64 8bcd5191a263d284
_mm256_cvtepu8_epi16 56727d1d734c9441
_mm256_cvtepu8_epi32 e161ebefc0c88bd6
_mm256_cvtepu8_epi64 5c549d69e0a5113a
_mm256_zextpd128_pd256 83d7bbed6ca46e53
_mm_broadcastsd_pd d12209b4ab51a19c
_mm256_broadcastsd_pd f9db837e6a249555
_mm256_set_m128i 94c836bc542eff6d
_mm256_setr_m128i 96a29f7b29ce05d6
_mm_sllv_epi32 cd16209233a35a6d
_mm_srav_epi32 6f4892c816dc67f1
_mm_srlv_epi32 3adb0311eb61e19e
_mm_cmpgt_epi64 5b2538be70cb9017
_mm256_loadu2_m128 c5d381e81b8dd253
_mm256_loadu2_m128d 18913ac76d5c6e05
_mm256_loadu2_m128i 2deff35ec2046f11
_mm256_storeu2_m128 0cecd91bf9680d9d
_mm256_storeu2_m128d 9b50b809b33f9327
_mm256_storeu2_m128i b9815324b96743cc
_mm_blend_epi32 050242a4f31a4078
_mm256_blendv_epi8 7617a1940df160f4
_mm_i32gather_epi32 9d0d3198c95e5d86
_mm_mask_i32gather_epi32 8230711406e5bca4
_mm256_i32gather_epi32 911da2b31a7f6816
_mm256_mask_i32gather_epi32 4e95a976fc702d81
_mm_i32gather_ps 327946dfe1a322ed
_mm_mask_i32gather_ps 13ae6ceff292c25b
_mm256_i32gather_ps 7e449e2f31bef6c8
_mm256_mask_i32gather_ps c571edf653e9b25d
_mm_i32gather_epi64 2c3c791863f33294
_mm256_i32gather_epi64 2fd96ab1a96740e8
_mm_mask_i32gather_epi64 682fd1a0a5e1f5bc
_mm256_mask_i32gather_epi64 02d5a2740b6d082e
_mm_i32gather_pd 1512e91fa791dade
_mm256_i32gather_pd 61465677ff1f6122
_mm_mask_i32gather_pd 5fca50b70971e62d
_mm256_mask_i32gather_pd fef260c210a7f05d
_mm_i64gather_epi32 e45309171c71e413
_mm_mask_i64gather_epi32 58ceeab7370a6694
_mm256_i64gather_epi32 9d0d3198c95e5d86
_mm256_mask_i64gather_epi32 8230711406e5bca4
_mm_i64gather_ps 0dd6f97176cc2a58
_mm_mask_i64gather_ps 72a5aefe333652d3
_mm256_i64gather_ps 327946dfe1a322ed
_mm256_mask_i64gather_ps 13ae6ceff292c25b
_mm_i64gather_epi64 3c9178d56561b4f3
_mm_mask_i64gather_epi64 ce97358728132f74
_mm256_i64gather_epi64 2fd96ab1a96740e8
_mm256_mask_i64gather_epi64 02d5a2740b6d082e
_mm_i64gather_pd 65aac6ee68830935
_mm_mask_i64gather_pd 34d989e043013ff9
_mm256_i64gather_pd 61465677ff1f6122
_mm256_mask_i64gather_pd fef260c210a7f05d
_mm_maskload_epi32 37c2a2e71021801f
_mm256_maskload_epi32 c1f50e1c54020922
_mm_maskload_epi64 becbf274b59447b0
_mm256_maskload_epi64 5898b556993b39c6
_mm_maskstore_epi32 1389c8853c960c58
_mm256_maskstore_epi32 07cf0f0a3dd83d9d
_mm_maskstore_epi64 83494fd6108470e0
_mm256_maskstore_epi64 ba3da5078247a090
_mm256_permute4x64_epi64 648f01272ccc6df3
_mm256_shuffle_epi32 a0d3fdd108675ee1
_mm256_shufflehi_epi16 644ee8ddd8933bc1
_mm256_shufflelo_epi16 840594ff015d1709
_mm256_slli_epi16 8b3678729fb24330
_mm256_slli_epi32 5312e0598fd5a897
_mm256_slli_epi64 ce5c5c34811ece5f
_mm256_slli_si256 c71cf7b34185b66b
_mm256_bslli_epi128 c71cf7b34185b66b
_mm256_srai_epi16 6aa52908817f7f9f
_mm256_srai_epi32 23968a2af2d309e8
_mm256_srli_si256 9c9a6d17ac38c04f
_mm256_bsrli_epi128 9c9a6d17ac38c04f
_mm256_srli_epi16 9b0cb63f33f8d328
_mm256_srli_epi32 4adc8e6ebb1a869a
_mm256_srli_epi64 2c5288133d719777
_mm256_permute4x64_pd 4f2008287c270ca2
_mm256_sll_epi16 a66b08a79a9881a0
_mm256_sll_epi32 7cdc66dfcfd7f848
_mm256_sll_epi64 f4219a290bd9f641
_mm256_sra_epi16 b074928de4a681e1
_mm256_sra_epi32 132dd3ea7124ce16
_mm256_srl_epi16 51aca50586a0624f
_mm256_srl_epi32 0527adabe08611fd
_mm256_srl_epi64 975d7ac5fec61d3d
_mm_sllv_epi64 7fd5e9013d862fc5
_mm_srlv_epi64 bd95f8192ec67b62
_mm256_sllv_epi64 05b8eb5629e2c466
_mm256_srlv_epi64 8dd6376d370ff3f4
_mm256_extract_epi8 92251ed0a7db4f2c
_mm256_extract_epi16 78c20260f8b49677
_mm_fmadd_pd e85efbfeac3d94fd
_mm_fmadd_sd ceee045639170e41
_mm_fmaddsub_pd 78306eae8fa4bba8
_mm_fmsub_pd fd98793a3bdab8ca
_mm_fmsub_sd 31082eb698cac140
_mm_fmsubadd_pd f9474ef64625d146
_mm_fnmadd_pd 9a19cfb17c5d1139
_mm_fnmadd_sd 7acca2cadba492f4
_mm_fnmsub_pd 5ce127700ecce1de
_mm_fnmsub_sd 40beaa07bc591033
_mm256_fmadd_pd 56dabd8cfa5ceed1
_mm256_fmaddsub_pd 58e19a5f57705df7
_mm256_fmsub_pd 7cdd7f84ac14f633
_mm256_fmsubadd_pd a0228ddb1dc14d79
_mm256_fnmadd_pd 8d0a899e0d002a61
_mm256_fnmsub_pd 375bcf4516aa3a6f
_mm_fmadd_ps b4a74db0bc73ee23
_mm_fmadd_ss d5ea0df01df2e77d
_mm_fmaddsub_ps 7156d869b7ff5229
_mm_fmsub_ps 12f7c80f9d3cb077
_mm_fmsub_ss 7f7ddff69b7e13a3
_mm_fmsubadd_ps d8ed1eadea7f036d
_mm_fnmadd_ps 36f86ca2e9bf55aa
_mm_fnmadd_ss 12f1bc88152a776a
_mm_fnmsub_ps 4b5cedbf11e08c4a
_mm_fnmsub_ss 0a388c1217641299
_mm256_fmadd_ps e9b5890e52c22086
_mm256_fmaddsub_ps acb759cb3ae5dc49
_mm256_fmsub_ps 83c9012567c55805
_mm256_fmsubadd_ps 221396b25fb2c382
_mm256_fnmadd_ps bb6dac4db3ef94c1
_mm256_fnmsub_ps 3c81cdede9c892d1
_mm_cvtps_ph 9e2c946f36b82393
_mm256_cvtps_ph 9789c502f888180c
_bextr_u32 a067d83bfc23f4bb
_bextr2_u32 f79d6efb78b7fb0e
_andn_u32 d13258a05126f625
_bzhi_u32 31c08ead6c28ec6b
_pdep_u32 fb8497e3ff91488a
_pext_u32 f4ffe549159891ae
_mm_crc32_u32 06d23e15a0037d4e
_blsi_u32 67df7f3b8d5c7f6b
_blsmsk_u32 1f77ff82ed1835be
_blsr_u32 f2d7230c4e215a86
_tzcnt_u32 c9dbd745ba24a50d
_mm_tzcnt_32 c9dbd745ba24a50d
_lzcnt_u32 bb711d8450765e96
_tzcnt_u16 1b77612b4bfb7061
_mulx_u32 83a491eee350687b
_mm_cmpistrm 944b35bd0f7e3226
_mm_cmpistri ec624da5018b688a
_mm_cmpistrz 03f82951d67b3438
_mm_cmpistrc c3668701468c53ae
_mm_cmpistrs c0b73ba90427d749
_mm_cmpistro 8f46723fffb3b3f9
_mm_cmpistra 61c0270934de83fc
_mm_cmpestrm f4152943885f0693
_mm_cmpestri bfb0ce122b27b4d9
_mm_cmpestrz d61a1a5a9f6679b6
_mm_cmpestrc c9e2b73dde3036b9
_mm_cmpestrs 128bdd367dc164b7
_mm_cmpestro 834dd798607af749
_mm_cmpestra e85587105eab32de
_mm_crc32_u8 3d9b7cde0341a08c
_mm_crc32_u16 fb4e6c1ce7dcf191
_mm256_insert_epi64 dbcd8ff13b7e3c54
_mm256_extract_epi64 c21e04b656b01f06
_bextr_u64 94b49ce3febb4a02
_bextr2_u64 c85410826ff9d3ce
_andn_u64 202291f3021d8060
_pdep_u64 02ac947d9a1c0817
_pext_u64 fb5a2f1bde6548d6
_mm_crc32_u64 8cbb875cab8cc333
_blsi_u64 5121cd4bbbab9536
_blsmsk_u64 229f2f6ff19eb0a2
_blsr_u64 636e9eb6df4592b3
_tzcnt_u64 9672e504078be65f
_mm_tzcnt_64 9672e504078be65f
_lzcnt_u64 2e794ad789b3affc
_mulx_u64 57e6c20704dc6331
_bzhi_u64 6368f583b746e0ee";
}

fn main() {
    // (Not asked for: the program is about what the operations give, and `x02` about asking.)
    #[cfg(target_arch = "x86_64")]
    {
        x86::all();
        let (n, all) = (x86::SAID.load(std::sync::atomic::Ordering::Relaxed), x86::WANT.lines().count());
        assert!(n == all || std::env::args().len() > 1, "{n} operations, not {all}");
    }
    println!("done");
}
