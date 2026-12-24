//! The arithmetic of `o01_overflow_checks_on` and `o01_overflow_checks_off`: each line shows a value, or the message of
//! the panic that an overflow check raised.
use std::hint::black_box as bb;
use std::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub};
use std::panic::{UnwindSafe, catch_unwind};

fn show<T: std::fmt::Debug>(what: &str, f: impl FnOnce() -> T + UnwindSafe) {
    match catch_unwind(f) {
        Ok(v) => println!("{what}: {v:?}"),
        Err(e) => println!("{what}: {}", e.downcast_ref::<&str>().copied().unwrap_or("another panic")),
    }
}

fn generic<T: Add<Output = T> + Mul<Output = T> + Copy>(a: T, b: T) -> T {
    a * b + a
}

fn generic_assign<T: AddAssign + MulAssign + Copy>(mut a: T, b: T) -> T {
    a *= b;
    a += b;
    a
}

/// Not inlined, so that std's functions are also reached from a function that the caller knows nothing about.
#[inline(never)]
fn total(v: &[u8]) -> u8 {
    v.iter().sum()
}

pub fn run() {
    // (The panics' messages name std's files, which rustc spells as the local `rust-src` path.)
    std::panic::set_hook(Box::new(|_| {}));

    // The user's own operators.
    show("add", || bb(250u8) + bb(10));
    show("sub", || bb(1u32) - bb(2));
    show("mul", || bb(i64::MAX) * bb(2));
    show("neg", || -bb(i8::MIN));
    show("shl", || bb(1u16) << bb(17u32));
    show("add 128", || bb(u128::MAX) + bb(1));
    show("+=", || {
        let mut x = bb(u16::MAX);
        x += bb(2);
        x
    });
    show("*=", || {
        let mut x = bb(i32::MAX);
        x *= bb(3);
        x
    });
    show("+= in a loop", || {
        let mut n = 0u8;
        for x in bb([100u8, 100, 100]) {
            n += x;
        }
        n
    });

    // std's functions that take the user crate's setting.
    show("sum", || total(bb(&[200, 100])));
    show("sum of values", || bb([1i32, i32::MAX]).into_iter().sum::<i32>());
    show("sum of a map", || bb([90u8, 90]).iter().map(|x| x * 1 + 60).sum::<u8>());
    show("product", || bb([2i32, i32::MAX]).iter().product::<i32>());
    show("product 64", || (1..=bb(21u64)).product::<u64>());
    show("abs", || bb(i32::MIN).abs());
    show("pow", || bb(3u8).pow(bb(6)));
    show("pow 64", || bb(10i64).pow(bb(19)));
    show("next_power_of_two", || bb(200u8).next_power_of_two());
    show("range", || {
        let mut it = bb(u8::MAX)..;
        (it.next(), it.next())
    });
    show("Add::add", || u8::add(bb(0xff), 1));
    show("Sub::sub", || u8::sub(bb(0), 1));
    show("Neg::neg", || i16::neg(bb(i16::MIN)));
    show("generic", || generic(bb(200u8), 2));
    show("generic assign", || generic_assign(bb(200u8), 2));
    show("fold", || bb([200u8, 100]).iter().copied().fold(0, Add::add));

    // The same functions without an overflow, and what never depends on the setting.
    show("fits", || (total(bb(&[100, 100])), bb(-5i32).abs(), bb(3u8).pow(5), bb(100u8).next_power_of_two()));
    show("wrapping", || (bb(250u8).wrapping_add(10), bb(3u8).wrapping_pow(6), bb(i32::MIN).wrapping_abs()));
    show("checked", || (bb(250u8).checked_add(10), bb(3u8).checked_pow(6), bb(i32::MIN).checked_abs()));
    show("div", || bb(1u32) / bb(0));
    show("div min", || bb(i32::MIN) / bb(-1));

    // Code of std that does arithmetic of its own.
    let mut v: Vec<u32> = (0..bb(1000)).map(|x| x * 7919 % 1009).collect();
    v.sort();
    let heap: std::collections::BinaryHeap<u32> = v.iter().map(|x| x ^ 5).collect();
    let map: std::collections::BTreeMap<u32, usize> = v.iter().enumerate().map(|(i, x)| (*x, i)).collect();
    println!(
        "{} {:?} {}",
        heap.into_sorted_vec()[500],
        map.range(300..).next(),
        format!("{:>8.3}|{:#x}", 2.5f64, v[999])
    );
}
