// The functions of `std::arch` for x86-64 that std writes with `asm!` and that need no instruction of their own: the
// streaming stores and loads, and `_bittest` and its like. Each is compared with a plain calculation of the same. And
// `cpuid`, whose answer must not be left-over memory.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;
    use std::hint::black_box;

    #[repr(C, align(64))]
    #[derive(Clone, Copy, PartialEq, Debug)]
    struct Room([u8; 96]);

    fn number(seed: &mut u64) -> u64 {
        *seed = seed.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
        *seed ^ *seed >> 29
    }

    fn room(seed: &mut u64) -> Room {
        Room(std::array::from_fn(|_| number(seed) as u8))
    }

    /// `store` writes the first `n` bytes of a value of 32 to byte 32 and nothing else.
    fn check(name: &str, n: usize, seed: &mut u64, store: &dyn Fn(*mut u8, &[u8; 32])) {
        for _ in 0..20 {
            let (before, value) = (room(seed), room(seed));
            let value: [u8; 32] = value.0[..32].try_into().unwrap();
            let (mut a, mut b) = (before, before);
            store(black_box(&raw mut a.0[32]), black_box(&value));
            b.0[32..32 + n].copy_from_slice(&value[..n]);
            assert_eq!(a, b, "{name}");
        }
    }

    unsafe fn of<T: Copy>(v: &[u8; 32]) -> T {
        unsafe { v.as_ptr().cast::<T>().read_unaligned() }
    }

    #[target_feature(enable = "avx")]
    unsafe fn wide(name: &str, p: *mut u8, v: &[u8; 32]) {
        unsafe {
            match name {
                "ps" => _mm256_stream_ps(p.cast(), of(v)),
                "pd" => _mm256_stream_pd(p.cast(), of(v)),
                _ => _mm256_stream_si256(p.cast(), of(v)),
            }
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn load_wide(p: *const u8) -> [u8; 32] {
        unsafe { std::mem::transmute(_mm256_stream_load_si256(p.cast())) }
    }

    #[target_feature(enable = "sse4.1")]
    unsafe fn load(p: *const u8) -> [u8; 16] {
        unsafe { std::mem::transmute(_mm_stream_load_si128(p.cast())) }
    }

    fn stores(seed: &mut u64) {
        unsafe {
            check("_mm_stream_ps", 16, seed, &|p, v| _mm_stream_ps(p.cast(), of(v)));
            check("_mm_stream_pd", 16, seed, &|p, v| _mm_stream_pd(p.cast(), of(v)));
            check("_mm_stream_si128", 16, seed, &|p, v| _mm_stream_si128(p.cast(), of(v)));
            check("_mm_stream_si32", 4, seed, &|p, v| _mm_stream_si32(p.cast(), of(v)));
            check("_mm_stream_si64", 8, seed, &|p, v| _mm_stream_si64(p.cast(), of(v)));
            let by_pointer: unsafe fn(*mut f32, __m128) = black_box(_mm_stream_ps);
            check("_mm_stream_ps by pointer", 16, seed, &|p, v| by_pointer(p.cast(), of(v)));
            // (What is_x86_feature_detected! says is not asked: the program is built with one compiler and may run in an
            // emulator that hides what it has. With `wide` as argument these run, too.)
            if std::env::args().any(|a| a == "wide") || is_x86_feature_detected!("avx2") {
                for name in ["ps", "pd", "si256"] {
                    check(name, 32, seed, &|p, v| wide(name, p, v));
                }
                let r = room(seed);
                assert_eq!(load_wide(black_box(&r.0[32])), r.0[32..64], "_mm256_stream_load_si256");
            }
            let r = room(seed);
            assert_eq!(load(black_box(&r.0[16])), r.0[16..32], "_mm_stream_load_si128");
            _mm_sfence();
        }
    }

    /// Bit `at` of the bytes counted from byte 48, and the bytes with that bit changed.
    fn plain(r: &Room, at: i64, change: fn(u8, u8) -> u8) -> (u8, Room) {
        let (byte, bit) = ((48 + at.div_euclid(8)) as usize, at.rem_euclid(8));
        let mut after = *r;
        after.0[byte] = change(r.0[byte], 1 << bit);
        (r.0[byte] >> bit & 1, after)
    }

    fn bits(seed: &mut u64) {
        // From 384 bits before to 383 behind: numbers other than the one at the address.
        for at in -384..384i64 {
            let r = room(seed);
            macro_rules! test {
                ($($f:ident $t:ty, $change:expr;)*) => {$({
                    let mut a = r;
                    let was = unsafe { $f((&raw mut a.0[48]).cast::<$t>(), black_box(at as $t)) };
                    assert_eq!((was, a), plain(&r, at, $change), "{} {at}", stringify!($f));
                })*};
            }
            test! {
                _bittest i32, |b, _| b;
                _bittestandset i32, |b, m| b | m;
                _bittestandreset i32, |b, m| b & !m;
                _bittestandcomplement i32, |b, m| b ^ m;
                _bittest64 i64, |b, _| b;
                _bittestandset64 i64, |b, m| b | m;
                _bittestandreset64 i64, |b, m| b & !m;
                _bittestandcomplement64 i64, |b, m| b ^ m;
            }
        }
    }

    #[inline(never)]
    fn fill_the_stack(x: u64) -> u64 {
        black_box([x; 2000])[7]
    }

    /// `cpuid` says nothing at all, or what a processor says; never what was in memory.
    fn cpuid() {
        for x in [0, 1, 7, 0x1337, u64::MAX] {
            fill_the_stack(black_box(x));
            let a = __cpuid(0);
            fill_the_stack(black_box(!x));
            let b = __cpuid_count(0, 0);
            assert_eq!(a, b, "cpuid(0)");
            assert!(a.eax < 0x100, "the highest leaf is {:#x}", a.eax);
            assert_eq!(a.eax == 0, a.ebx == 0 && a.ecx == 0 && a.edx == 0, "{a:x?}");
            assert_eq!(__get_cpuid_max(0).0, a.eax);
        }
    }

    pub fn run() {
        cpuid();
        let mut seed = 7;
        stores(&mut seed);
        bits(&mut seed);
    }
}

fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
    println!("done");
}
