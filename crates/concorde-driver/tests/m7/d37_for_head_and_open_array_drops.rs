//@ editions: 2021 2024
// Two drop-order rules of rustc's MIR building. A `for` loop's head temporaries are dropped when the loop ends (its
// desugaring is `{ let result = match into_iter(head) { .. }; result }`), also when the loop is a block's tail before
// edition 2024, where a tail's temporaries otherwise outlive the block's locals. And a temporary a pattern may move a
// part of is dropped as rustc's open drop whatever moved at run time: `match [a, b] { [V2(x), ..] => .., _ => .. }`
// drops `b` first, then `a`, even when the first arm did not run. Found by the fuzzer (`tools/fuzz`, seeds 32, 39).
#[derive(Debug, Default)]
struct D(u32);

impl Drop for D {
    fn drop(&mut self) {
        println!("drop D({})", self.0);
    }
}

#[derive(Debug, Default)]
struct S0 {
    a: u32,
    b: (D, D),
}

enum E {
    V1(String, D),
    V2(String),
}

fn gapply<T, R, F: FnOnce(T) -> R>(x: T, f: F) -> R {
    f(x)
}

fn tail_for() {
    let _keep = D(100);
    for x in vec![gapply(S0 { a: 4, b: (D(48), D(49)), ..Default::default() }.b.0, |v| v)] {
        println!("iter {:?}", x);
    }
}

fn tail_for_break() {
    let _keep = D(200);
    for x in [D(1), D(2), D(3)].into_iter().chain(vec![S0 { a: 1, b: (D(4), D(5)), ..S0::default() }.b.1]) {
        if x.0 == 2 {
            break;
        }
    }
}

fn open_array(k: u8) {
    match [E::V1("a".to_string(), D(60)), if k > 0 { E::V2(k.to_string()) } else { E::V1("b".to_string(), D(61)) }] {
        [E::V2(b), ..] => println!("v2 {}", b),
        [_, E::V2(b)] => println!("second v2 {}", b),
        _ => println!("other"),
    }
    println!("after match");
}

fn open_array_moved(k: u8) {
    match [E::V2(k.to_string()), E::V1("c".to_string(), D(70)), E::V1("d".to_string(), D(71))] {
        [E::V2(b), E::V1(s, d), ..] if k > 1 => println!("moved {} {} {:?}", b, s, d),
        _ => println!("kept"),
    }
}

fn main() {
    tail_for();
    tail_for_break();
    open_array(0);
    open_array(3);
    open_array_moved(1);
    open_array_moved(2);
}
