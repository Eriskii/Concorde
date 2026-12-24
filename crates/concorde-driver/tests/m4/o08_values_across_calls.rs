// Many values live across calls. A caller may keep them in registers that a small callee is known not to overwrite; what
// is called through a pointer or a trait object, or unwinds, may overwrite everything a call may.
use std::cell::Cell;
use std::hint::black_box as bb;
use std::panic::{AssertUnwindSafe, catch_unwind};

#[inline(never)]
fn tiny(x: u64) -> u64 {
    x.rotate_left(7) ^ 0x55
}
#[inline(never)]
fn tiny_f(x: f64) -> f64 {
    x * 1.5 + 0.25
}
/// Overwrites much more than `tiny`.
#[inline(never)]
fn greedy(x: u64) -> u64 {
    let v: [u64; 12] = std::array::from_fn(|i| bb(x.wrapping_mul(i as u64 + 3)));
    v.iter().zip(v.iter().rev()).fold(x, |s, (a, b)| s.wrapping_add(a ^ b.rotate_left(9)))
}
/// Small itself, but what it calls is not.
#[inline(never)]
fn relay(x: u64) -> u64 {
    greedy(x) + 1
}
/// Recursive: nothing is known of it while it is compiled.
#[inline(never)]
fn down(n: u64, a: u64, b: u64) -> u64 {
    if n == 0 { a ^ b } else { down(n - 1, tiny(a), b).wrapping_add(a.wrapping_mul(b)) }
}
/// Two that call each other.
#[inline(never)]
fn even(n: u64, k: u64) -> u64 {
    if n == 0 { k } else { odd(n - 1, k + 3).wrapping_mul(k | 1) }
}
#[inline(never)]
fn odd(n: u64, k: u64) -> u64 {
    if n == 0 { !k } else { even(n - 1, k ^ 5).wrapping_add(k) }
}

trait Op {
    fn go(&self, x: u64) -> u64;
}
struct Small(u64);
struct Big(u64);
impl Op for Small {
    #[inline(never)]
    fn go(&self, x: u64) -> u64 {
        x + self.0
    }
}
impl Op for Big {
    #[inline(never)]
    fn go(&self, x: u64) -> u64 {
        greedy(x) ^ self.0
    }
}

macro_rules! mix {
    ($a:expr, $($call:expr),+ $(,)?) => {{
        let a: &[u64; 10] = $a;
        let [mut b, mut c, mut d, mut e, mut f, mut g, mut h, mut i, mut j, mut k] = *a;
        let (mut x, mut y, mut z) = (b as f64, c as f64 * 0.5, d as f64 - 1.0);
        $(
            let r: u64 = $call(b ^ k);
            (b, c, d, e, f) = (c.wrapping_add(r), d ^ e, e.wrapping_mul(3), f.wrapping_sub(g), g | 1);
            (g, h, i, j, k) = (h.rotate_left(3), i ^ r, j.wrapping_add(k), k ^ b, r);
            (x, y, z) = (y + 1.0, z * 0.5, tiny_f(x));
        )+
        let ints = [b, c, d, e, f, g, h, i, j, k].iter().fold(0u64, |s, v| s.rotate_left(5) ^ v);
        (ints, x.to_bits() ^ y.to_bits().rotate_left(1) ^ z.to_bits().rotate_left(2))
    }};
}

#[inline(never)]
fn direct(a: &[u64; 10]) -> (u64, u64) {
    mix!(a, tiny, tiny, greedy, tiny, relay, tiny, |x| down(6, x, 11), tiny, |x| even(5, x), tiny)
}
#[inline(never)]
fn pointers(a: &[u64; 10], fs: &[fn(u64) -> u64; 3]) -> (u64, u64) {
    mix!(a, fs[0], tiny, fs[1], tiny, fs[2], fs[0], tiny)
}
#[inline(never)]
fn objects(a: &[u64; 10], os: &[Box<dyn Op>]) -> (u64, u64) {
    mix!(a, |x| os[0].go(x), tiny, |x| os[1].go(x), tiny, |x| os[2].go(x), tiny)
}

thread_local!(static SEEN: Cell<u64> = const { Cell::new(3) });
/// The address of a thread-local may take a call of its own.
#[inline(never)]
fn locals(a: &[u64; 10]) -> (u64, u64) {
    let bump = |x: u64| {
        SEEN.with(|s| {
            s.set(s.get().wrapping_mul(31).wrapping_add(x));
            s.get()
        })
    };
    mix!(a, bump, tiny, bump, greedy, bump, tiny)
}

#[inline(never)]
fn may_panic(x: u64) -> u64 {
    if x % 7 == 3 {
        std::panic::panic_any(x);
    }
    x + 2
}
struct AddOnDrop<'a>(&'a Cell<u64>, u64);
impl Drop for AddOnDrop<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get().rotate_left(1) ^ tiny(self.1));
    }
}
/// Values live into the landing pad and past the call that may unwind.
#[inline(never)]
fn unwinds(a: &[u64; 10], out: &Cell<u64>) -> u64 {
    let [b, c, d, e, f, g, h, i, j, k] = *a;
    let _x = AddOnDrop(out, b ^ c);
    let r = may_panic(d);
    let _y = AddOnDrop(out, e ^ f ^ r);
    let s = tiny(may_panic(g ^ r));
    let _z = AddOnDrop(out, h.wrapping_mul(i) ^ s);
    may_panic(j.wrapping_add(s)) ^ k ^ b.wrapping_mul(r) ^ c ^ d ^ e ^ f ^ g ^ h ^ i
}

fn everything(seed: u64) -> [u64; 9] {
    let a: [u64; 10] = std::array::from_fn(|i| bb(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(i as u32 * 6) >> 20));
    let fs: [fn(u64) -> u64; 3] = bb([greedy, tiny, relay]);
    let os: Vec<Box<dyn Op>> = bb(vec![Box::new(Big(seed)), Box::new(Small(9)), Box::new(Big(1))]);
    let (d, p, o, l) = (direct(&a), pointers(&a, &fs), objects(&a, &os), locals(&a));
    let out = Cell::new(1);
    let mut u = 0u64;
    for k in 0..8 {
        let mut a = a;
        a[3] += k;
        a[6] ^= k * 5;
        u = u.rotate_left(3)
            ^ catch_unwind(AssertUnwindSafe(|| unwinds(&a, &out))).unwrap_or_else(|e| !*e.downcast::<u64>().unwrap());
    }
    [d.0, d.1, p.0, p.1, o.0, o.1, l.0, l.1, u ^ out.get().rotate_left(32)]
}

fn main() {
    std::panic::set_hook(Box::new(|_| {}));
    for seed in 1..4 {
        println!("{:x?}", everything(seed));
    }
    let work = |t: u64| std::thread::spawn(move || (0..200).map(|s| everything(t * 1000 + s)).collect::<Vec<_>>());
    let threads: Vec<_> = (0..8).map(work).collect();
    let mut sum = [0u64; 9];
    for t in threads {
        for r in t.join().unwrap() {
            sum.iter_mut().zip(r).for_each(|(s, v)| *s = s.rotate_left(1).wrapping_add(v));
        }
    }
    println!("{sum:x?}");
}
