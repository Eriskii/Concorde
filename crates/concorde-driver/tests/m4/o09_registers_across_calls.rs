// Values live across calls of small functions that need particular registers: shifts, divisions, 128-bit products, atomics,
// jump tables, large frames, copies, thread-locals, caught panics. A caller may keep a value in a register that the callee
// is known not to overwrite, so whatever a callee borrows it must restore.
use std::cell::Cell;
use std::hint::black_box as bb;
use std::mem::MaybeUninit;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicU32, Ordering::*};

static A: AtomicU64 = AtomicU64::new(5);
static B: AtomicU8 = AtomicU8::new(5);
static C: AtomicU32 = AtomicU32::new(9);
static TABLE: [u64; 8] = [3, 1, 4, 1, 5, 9, 2, 6];

// Small functions, each with registers of its own that it needs.
#[inline(never)] fn big_frame(x: u64) -> u64 { let mut a = [const { MaybeUninit::<u64>::uninit() }; 3000]; let i = (x % 3000) as usize; a[i].write(x ^ 7); a[(i + 1) % 3000].write(x); unsafe { a[i].assume_init().wrapping_add(a[(i + 1) % 3000].assume_init()) } }
#[inline(never)] fn huge_frame(x: u64) -> u64 { let mut a = [const { MaybeUninit::<u64>::uninit() }; 40000]; let i = (x % 40000) as usize; a[i].write(x); unsafe { a[i].assume_init() ^ 1 } }
#[inline(never)] fn table(x: u64) -> u64 { match x % 9 { 0 => x + 1, 1 => x ^ 0xff, 2 => x.rotate_left(3), 3 => TABLE[(x >> 5) as usize % 8], 4 => !x, 5 => x >> 3, 6 => x << 5, 7 => x.wrapping_mul(9), _ => 77 } }
#[inline(never)] fn shifts(x: u64) -> u64 { (x << (x & 31)) ^ (x >> (x >> 8 & 63)) ^ ((x as i64) >> (x >> 16 & 63)) as u64 ^ (x as u32).rotate_right((x >> 3) as u32 & 31) as u64 }
#[inline(never)] fn divide(x: u64) -> u64 { let d = (x >> 7 & 0xffff) + 3; (x / d + x % (d + 2)).wrapping_add(((x as i32 as i64) / (d as i64 + 1)) as u64) }
#[inline(never)] fn high(x: u64) -> u64 { ((x as u128 * 0x9E37_79B9_7F4A_7C15) >> 64) as u64 }
#[inline(never)] fn wide(x: u64) -> u64 { let a = (x as u128) << 37 | x as u128; let b = a.wrapping_mul(a ^ 5); (b >> 64) as u64 ^ b as u64 }
#[inline(never)] fn atomics(x: u64) -> u64 { let a = A.fetch_xor(x, SeqCst); let b = B.compare_exchange(5, 5, AcqRel, Relaxed).unwrap_or_else(|v| v); let c = C.fetch_max(9, Relaxed); A.store(a, SeqCst); let _ = A.compare_exchange_weak(1, 2, SeqCst, Relaxed); a ^ b as u64 ^ c as u64 }
#[inline(never)] fn floats(x: u64) -> u64 { let f = x as f64; let g = (f.sqrt() * 1.25 + (x as u32 as f32) as f64).max(3.0); g as u64 ^ (g as f32).to_bits() as u64 ^ (f < g) as u64 ^ (f as i32) as u64 }
#[inline(never)] fn bits(x: u64) -> u64 { x.count_ones() as u64 ^ (x.leading_zeros() as u64) << 8 ^ (x.trailing_zeros() as u64) << 16 ^ x.swap_bytes() ^ x.reverse_bits() }
#[inline(never)] fn copies(x: u64) -> u64 { let a = [x, x + 1, x ^ 3, 4, x, 6, 7, x, 9, 10, x, 12]; let mut b = [0u64; 12]; let i = (x & 7) as usize; b[..].copy_from_slice(bb(&a)); b[i] ^ b[i + 4] ^ b[11] }
#[inline(never)] fn many(a: u64, b: u64, c: u64, d: u64, e: u64, f: u64, g: u64, h: u64, i: u64, x: f64) -> (u64, u64, f64) { (a ^ b.wrapping_mul(c) ^ g, d.wrapping_add(e) ^ f ^ h.wrapping_sub(i), x * 0.5 + a as f64) }
#[inline(never)] fn tail(x: u64) -> u64 { if x & 1 == 0 { table(x ^ 6) } else { shifts(x | 3) } }
#[inline(never)] fn loops(x: u64) -> u64 { let mut s = 0u64; let mut i = 0; while i < (x & 15) { s = s.wrapping_mul(31).wrapping_add(i ^ x); i += 1 } s }
#[inline(never)] fn checked(x: u64) -> u64 { if x == 12345 { panic!("no") } x.checked_mul(3).unwrap_or(x) }
#[inline(never)] fn catches(x: u64) -> u64 { catch_unwind(AssertUnwindSafe(|| if x % 3 == 0 { std::panic::panic_any(x) } else { x ^ 8 })).unwrap_or_else(|e| *e.downcast::<u64>().unwrap() + 1) }
thread_local!(static T: Cell<u64> = const { Cell::new(1) });
#[inline(never)] fn local(x: u64) -> u64 { T.with(|t| { let v = t.get().rotate_left(1) ^ x; t.set(v); v }) }
struct D<'a>(&'a Cell<u64>);
impl Drop for D<'_> { #[inline(never)] fn drop(&mut self) { self.0.set(self.0.get().wrapping_mul(3) ^ 1) } }
#[inline(never)] fn drops(x: u64) -> u64 { let c = Cell::new(x); { let _a = D(&c); let _b = D(&c); } c.get() }

macro_rules! hold { ($name:ident, $f:expr) => {
    // Thirteen integers and nine floats live across three calls.
    #[inline(never)] fn $name(a: &[u64; 13], w: &[f64; 9]) -> u64 {
        let [b, c, d, e, f, g, h, i, j, k, l, m, n] = *a; let [p, q, r, s, t, u, v, y, z] = *w;
        let fun = $f;
        let r1 = fun(b ^ c); let (b2, d2) = (b.wrapping_add(r1), d ^ r1); let p2 = p + 1.0;
        let r2 = fun(d2 ^ e); let r3 = fun(r2.wrapping_mul(f) ^ n);
        let i1 = [b2, c, d2, e, f, g, h, i, j, k, l, m, n, r1, r2, r3].iter().fold(0u64, |s, x| s.rotate_left(7) ^ x);
        let f1 = [p2, q, r, s, t, u, v, y, z].iter().fold(0u64, |s, x| s.rotate_left(9) ^ x.to_bits());
        i1 ^ f1.rotate_left(1)
    } } }
hold!(h0, big_frame); hold!(h1, huge_frame); hold!(h2, table); hold!(h3, shifts); hold!(h4, divide); hold!(h5, high); hold!(h6, wide);
hold!(h7, atomics); hold!(h8, floats); hold!(h9, bits); hold!(h10, copies); hold!(h11, tail); hold!(h12, loops); hold!(h13, checked);
hold!(h14, catches); hold!(h15, local); hold!(h16, drops);
hold!(h17, |x: u64| { let (a, b, c) = many(x, x + 1, 3, x ^ 4, 5, x >> 6, 7, x << 8, 9, x as f64); a ^ b ^ c.to_bits() });

fn main() {
    std::panic::set_hook(Box::new(|_| {}));
    let fs = [h0, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15, h16, h17];
    for (k, f) in fs.iter().enumerate() {
        let mut s = 0u64;
        for seed in 1..400u64 {
            let a: [u64; 13] = std::array::from_fn(|i| bb((seed * 0x9E37_79B9).rotate_left(i as u32 * 5) >> (i % 7)));
            let w: [f64; 9] = std::array::from_fn(|i| bb(seed as f64 * 0.75 + i as f64));
            s = s.rotate_left(5) ^ f(&a, &w);
        }
        println!("{k} {s:x}");
    }
}
