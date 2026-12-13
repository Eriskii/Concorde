// Values built in their destination (lower7): `let` initializers, block / `if` / `match` tails, aggregates and their
// fields, call results through sret, constructor calls, arguments passed by pointer, `vec![..]` into its box,
// `mem::zeroed`, `[x; N]` fills. Drops of partly built values when a later part panics; a callee that mutates its
// by-pointer argument; temporaries borrowed while the result of the same type is made.

use std::cell::RefCell;
use std::panic::{AssertUnwindSafe, catch_unwind};

thread_local! {
    static LOG: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

fn log(s: impl Into<String>) {
    LOG.with(|l| l.borrow_mut().push(s.into()));
}

fn take_log() -> Vec<String> {
    LOG.with(|l| std::mem::take(&mut *l.borrow_mut()))
}

#[derive(Debug, Clone, PartialEq)]
struct D(&'static str, [u64; 4]);

impl Drop for D {
    fn drop(&mut self) {
        log(format!("drop {}", self.0));
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Big([u64; 8]);

fn big(n: u64) -> Big {
    let mut b = Big([0; 8]);
    for (i, x) in b.0.iter_mut().enumerate() {
        *x = n * 10 + i as u64;
    }
    b
}

fn mutate(mut b: Big) -> u64 {
    b.0[0] += 1000;
    b.0.iter().sum()
}

fn pair(a: Big, b: Big) -> (Big, Big) {
    (b, a)
}

fn maybe(n: u64) -> Option<Big> {
    if n == 0 {
        return None;
    }
    Some(big(n))
}

fn early(n: u64) -> Big {
    if n > 5 {
        return Big([n; 8]);
    }
    let x = big(n);
    Big([x.0[7], x.0[6], x.0[5], x.0[4], x.0[3], x.0[2], x.0[1], x.0[0]])
}

fn fails(on: bool) -> D {
    if on {
        panic!("boom");
    }
    D("made", [1, 2, 3, 4])
}

struct Holder {
    a: D,
    b: D,
    c: D,
}

fn concat(s: &String) -> String {
    let mut t = s.clone();
    t.push('!');
    t
}

fn add(a: Big, b: Big) -> Big {
    let mut r = a;
    for i in 0..8 {
        r.0[i] += b.0[i];
    }
    r
}

#[derive(Debug)]
enum E {
    A(Big),
    B { x: u64, y: Big },
    C,
}

fn pick(n: u64) -> E {
    match n % 3 {
        0 => E::A(big(n)),
        1 => E::B { x: n, y: big(n + 1) },
        _ => E::C,
    }
}

struct Checked(u64, &'static str);

impl Drop for Checked {
    fn drop(&mut self) {
        assert_eq!(self.0, 22, "{}", self.1);
        log(format!("dropped {}", self.1));
    }
}

#[allow(dead_code)]
struct Outer {
    c: Checked,
    a: u64,
    pad: [u64; 4],
}

// A value being made where the result goes, abandoned by a `return` (or `break`) inside it: its parts are dropped
// before the other value is stored there.
#[allow(unreachable_code)]
fn nested_return(early: bool) -> Result<Outer, (u64, [u64; 4])> {
    if early {
        return Ok(Outer { c: Checked(22, "ret"), a: return Err((32, [1; 4])), pad: [0; 4] });
    }
    Ok(Outer { c: Checked(22, "tail"), a: return Err((33, [2; 4])), pad: [0; 4] })
}

#[allow(unreachable_code)]
fn nested_break() -> Outer {
    let v = 'b: {
        Outer { c: Checked(22, "blk"), a: break 'b Outer { c: Checked(22, "brk"), a: 5, pad: [3; 4] }, pad: [0; 4] }
    };
    v
}

fn main() {
    // Plain lets and tails.
    let a = big(1);
    let b = { let t = big(2); Big([t.0[1]; 8]) };
    let c = if a.0[0] == 10 { big(3) } else { big(4) };
    let d = match b.0[0] { 21 => (big(5), 1u8), _ => (big(6), 2u8) };
    println!("{:?} {:?} {:?} {:?}", a.0[0], b.0, c.0[7], (d.0.0[2], d.1));

    // A callee that changes its own copy: the caller's value stays.
    let x = big(7);
    println!("{} {}", mutate(x), x.0[0]);
    println!("{}", mutate(big(8)));
    let (p, q) = pair(big(1), big(2));
    println!("{} {}", p.0[0], q.0[0]);
    let s = pair(pair(big(3), big(4)).1, big(5));
    println!("{} {}", s.0.0[0], s.1.0[0]);

    // Constructors and enums.
    let m = maybe(3);
    let n = maybe(0);
    println!("{:?} {:?}", m.map(|b| b.0[1]), n.is_none());
    for i in 0..4 {
        match pick(i) {
            E::A(b) => println!("A {}", b.0[0]),
            E::B { x, y } => println!("B {} {}", x, y.0[0]),
            E::C => println!("C"),
        }
    }
    println!("{:?} {:?}", early(2).0, early(9).0);

    // Arrays and repeats.
    let arr = [big(1), big(2), big(3)];
    let rep = [big(4); 3];
    let bytes = [7u8; 1000];
    let zeros = [0u32; 1000];
    let words = [3u64; 20];
    println!("{} {} {} {} {}", arr[2].0[0], rep[2].0[7], bytes.iter().map(|&b| b as u32).sum::<u32>(),
        zeros.iter().sum::<u32>(), words.iter().sum::<u64>());
    let nested = [[1u16; 40]; 30];
    println!("{}", nested.iter().flatten().map(|&x| x as u32).sum::<u32>());

    // `mem::zeroed` and `vec![..]` in place.
    let z: [u64; 64] = unsafe { std::mem::zeroed() };
    let v = vec![unsafe { std::mem::zeroed::<[u8; 4096]>() }];
    let w = vec![big(9), big(10)];
    println!("{} {} {} {}", z.iter().sum::<u64>(), v[0].len(), v[0][4095], w[1].0[3]);

    // A part that panics: the parts made before it are dropped, in rustc's order.
    let r = catch_unwind(AssertUnwindSafe(|| {
        let h = Holder { a: D("a", [0; 4]), b: fails(false), c: fails(true) };
        log(format!("built {:?}", h.a));
    }));
    println!("{} {:?}", r.is_err(), take_log());
    let r = catch_unwind(AssertUnwindSafe(|| {
        let t = (D("t0", [0; 4]), (D("t1", [1; 4]), fails(true)));
        drop(t);
    }));
    println!("{} {:?}", r.is_err(), take_log());
    let r = catch_unwind(AssertUnwindSafe(|| {
        let v = vec![D("v0", [0; 4]), fails(true)];
        drop(v);
    }));
    println!("{} {:?}", r.is_err(), take_log());
    let r = catch_unwind(AssertUnwindSafe(|| Some((D("s0", [0; 4]), fails(true)))));
    println!("{} {:?}", r.is_err(), take_log());

    // Temporaries of the result's type borrowed while the result is made.
    let base = String::from("ab");
    let s2 = concat(&(base.clone() + "cd"));
    let s3: String = concat(&concat(&s2));
    println!("{s2} {s3} {base}");
    let g = add(add(big(1), big(2)), add(big(3), big(4)));
    println!("{:?}", g.0);
    let h = { let k = add(big(1), big(1)); add(k, k) };
    println!("{:?}", h.0[0]);

    // Loops with values, and a value made in a loop body each round.
    let mut acc = 0;
    let found = loop {
        let item = big(acc);
        if item.0[0] > 30 {
            break item;
        }
        acc += 1;
    };
    println!("{} {}", acc, found.0[0]);
    let mut total = 0;
    for i in 0..3 {
        let hold = Holder { a: D("x", [i; 4]), b: D("y", [i; 4]), c: D("z", [i; 4]) };
        total += hold.a.1[0] + hold.c.1[3];
    }
    println!("{total} {:?}", take_log().len());

    let r1 = nested_return(true).err().map(|e| e.0);
    let r2 = nested_return(false).err().map(|e| e.0);
    let b = nested_break();
    println!("{r1:?} {r2:?} {} {:?}", b.a, take_log());
    drop(b);
    println!("{:?}", take_log());

    // Large values in a thread.
    let t = std::thread::Builder::new()
        .stack_size(4 << 20)
        .spawn(|| {
            let v = vec![unsafe { std::mem::zeroed::<[u8; 100_000]>() }];
            let b: Box<[u64; 20_000]> = Box::new([5; 20_000]);
            v[0].len() as u64 + b.iter().sum::<u64>()
        })
        .unwrap();
    println!("{}", t.join().unwrap());
}
