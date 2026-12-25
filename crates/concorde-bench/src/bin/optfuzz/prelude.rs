//! The part every generated program shares: inputs from a seed, printing, catching panics.

pub const HEAD: &str = r#"#![allow(warnings, arithmetic_overflow, unconditional_panic, overflowing_literals, invalid_nan_comparisons)]
use std::cell::{Cell, UnsafeCell};
use std::hint::black_box as bb;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, Ordering::*};

static A8: AtomicU8 = AtomicU8::new(3);
static A32: AtomicU32 = AtomicU32::new(5);
static A64: AtomicU64 = AtomicU64::new(7);
static AT: AtomicU32 = AtomicU32::new(0);

struct R(u64);
impl R {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn len(&mut self) -> usize {
        let k = self.next() as usize;
        match k % 10 {
            0 => k / 10 % 5,
            1 => 5 + k / 10 % 5,
            2 => 14 + k / 10 % 5,
            3 => 30 + k / 10 % 5,
            4 => 47 + k / 10 % 3,
            5 => 62 + k / 10 % 6,
            _ => k / 10 % 68,
        }
    }
    fn vec<T: Arb>(&mut self) -> Vec<T> {
        let n = self.len();
        let kind = self.next() % 4;
        let same = T::arb(self);
        (0..n).map(|_| if kind == 0 && self.next() % 8 != 0 { same } else { T::arb(self) }).collect()
    }
}
trait Arb: Copy {
    fn arb(r: &mut R) -> Self;
}
trait Show {
    fn show(&self, o: &mut String);
}
macro_rules! ints { ($($t:ident)*) => { $(
    impl Arb for $t {
        fn arb(r: &mut R) -> $t {
            let k = r.next();
            let v = (((r.next() as u128) << 64) | r.next() as u128) as $t;
            match k % 10 {
                0 => 0,
                1 => 1,
                2 => $t::MAX,
                3 => $t::MIN,
                4 => (k / 16 % 4) as $t ^ $t::MAX,
                5 => (1 as $t).wrapping_shl((k / 16) as u32),
                6 | 7 => (k / 16 % 100) as $t,
                _ => v,
            }
        }
    }
    impl Show for $t {
        fn show(&self, o: &mut String) { o.push_str(&self.to_string()); }
    }
)* } }
ints!(i8 u8 i16 u16 i32 u32 i64 u64 i128 u128 isize usize);
impl Arb for bool {
    fn arb(r: &mut R) -> bool { r.next() & 4 != 0 }
}
impl Show for bool {
    fn show(&self, o: &mut String) { o.push(if *self { 't' } else { 'f' }); }
}
macro_rules! floats { ($($t:ident $u:ident $f:ident)*) => { $(
    impl Arb for $t {
        fn arb(r: &mut R) -> $t {
            let k = r.next();
            match k % 12 {
                0 => 0.0,
                1 => -0.0,
                2 => $t::INFINITY,
                3 => $t::NEG_INFINITY,
                4 => $t::NAN,
                5 => $t::from_bits((k / 16 % 9) as $u + 1),
                6 => $t::MAX,
                7 => $f($t::from_bits(r.next() as $u)),
                8 | 9 => (k / 16 % 2000) as $t / 8.0 - 100.0,
                _ => (k / 16 % 40) as $t - 20.0,
            }
        }
    }
    impl Show for $t {
        fn show(&self, o: &mut String) { o.push_str(&format!("{:x}", $f(*self).to_bits())); }
    }
    /// The one NaN whose bits may be looked at.
    fn $f(x: $t) -> $t { if x != x { $t::from_bits(<$t>::INFINITY.to_bits() | (1 << (<$t>::MANTISSA_DIGITS - 2))) } else { x } }
)* } }
floats!(f32 u32 nf32 f64 u64 nf64);
impl<T: Show> Show for [T] {
    fn show(&self, o: &mut String) {
        let mut s = String::new();
        for x in self {
            x.show(&mut s);
            s.push(' ');
        }
        if self.len() > 24 {
            let h = s.bytes().fold(0xCBF2_9CE4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01B3));
            s = format!("{}.. {} #{h:x} ", s.split(' ').take(4).collect::<Vec<_>>().join(" "), self.len());
        }
        o.push_str(&format!("[{}]", s.trim_end()));
    }
}
impl<T: Show> Show for Vec<T> {
    fn show(&self, o: &mut String) { self[..].show(o); }
}
impl<T: Show, const N: usize> Show for [T; N] {
    fn show(&self, o: &mut String) { self[..].show(o); }
}
impl<T: Arb, const N: usize> Arb for [T; N] {
    fn arb(r: &mut R) -> [T; N] { std::array::from_fn(|_| T::arb(r)) }
}
impl<T: Show> Show for Option<T> {
    fn show(&self, o: &mut String) {
        match self {
            Some(x) => x.show(o),
            None => o.push_str("none"),
        }
    }
}
impl<T: Show, U: Show> Show for (T, U) {
    fn show(&self, o: &mut String) {
        self.0.show(o);
        o.push(',');
        self.1.show(o);
    }
}
impl<T: Show, U: Show> Show for Result<T, U> {
    fn show(&self, o: &mut String) {
        match self {
            Ok(x) => x.show(o),
            Err(x) => {
                o.push_str("err ");
                x.show(o)
            }
        }
    }
}
impl Show for () {
    fn show(&self, _: &mut String) {}
}
/// Writes to its cell when dropped: shows which drops ran, and in which order.
struct G<'a>(&'a Cell<u64>, u64);
impl Drop for G<'_> {
    fn drop(&mut self) { self.0.set(self.0.get().wrapping_mul(31).wrapping_add(self.1)); }
}
/// Leaves garbage where the next function has its frame: another in every run.
#[inline(never)]
fn dirty() {
    let mut a = [std::mem::MaybeUninit::<u64>::uninit(); 1500];
    let v = AT.load(Relaxed) as u64;
    for x in &mut a {
        unsafe { x.as_mut_ptr().write_volatile(v.wrapping_mul(0x0101_0101_0101_0101)) };
    }
    bb(&a);
}
fn call<T: Show>(name: &str, f: impl FnOnce() -> T) {
    dirty();
    let mut s = String::from(name);
    s.push_str(" = ");
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(v) => v.show(&mut s),
        Err(e) => {
            let what = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()));
            s.push_str(&format!("panic: {}", what.unwrap_or_default()));
        }
    }
    println!("{s}");
}
fn put<T: Show + ?Sized>(name: &str, v: &T) {
    let mut s = format!("  {name} ");
    v.show(&mut s);
    println!("{s}");
}
fn start() {
    AT.store(std::env::args().nth(1).map_or(0, |a| a.parse().unwrap()), Relaxed);
    std::panic::set_hook(Box::new(|i| println!("  at {}", i.location().unwrap())));
}
fn finish() {
    println!("{} {} {}", A8.load(Relaxed), A32.load(Relaxed), A64.load(Relaxed));
}
"#;
