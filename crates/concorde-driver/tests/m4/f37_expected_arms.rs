// An `if` / `match` / `loop` / block checked against a known type (an annotated `let`, a `return` operand) has that
// type: each arm and `break` value coerces to it on its own (rustc's `ExpectHasType` as the `CoerceMany` target). The
// arms unified with the first arm's type, so only one of them was unsized: std's `Debug for Output` printed a `&str`
// with `Vec<u8>`'s vtable (`stdout: []`), a thin `&Vec<u8>` read as a fat pointer crashed, and `break &y` of a
// `[u32; 1]` was read as the first `break`'s `[u32; 3]`.
use std::fmt::Debug;

fn pick(b: bool, s: &str, v: &Vec<u8>) {
    let d: &dyn Debug = if b { &s } else { v };
    println!("{d:?}");
}

fn utf8(v: &Vec<u8>) {
    let r = std::str::from_utf8(v);
    let d: &dyn Debug = match r {
        Ok(ref s) => s,
        Err(_) => v,
    };
    println!("{d:?}");
}

fn block(n: &u32) -> &dyn Debug {
    let d: &dyn Debug = {
        let k = n;
        k
    };
    d
}

fn ret(b: bool, n: &u32, s: &'static str) -> &'static dyn Debug {
    if b {
        return match s.len() {
            0 => &"empty",
            _ => &7u8,
        };
    }
    let _ = n;
    &()
}

fn main() {
    let v = vec![1u8, 2];
    pick(true, "x", &v);
    pick(false, "x", &v);
    utf8(&b"hi".to_vec());
    utf8(&vec![0xff]);
    println!("{:?} {:?} {:?}", block(&3), ret(true, &1, ""), ret(true, &1, "a"));
    let s: &[u8] = if v.len() > 1 { &[9, 9, 9] } else { &v };
    println!("{s:?}");
    let (x, y) = ([17u32, 17, 17], [17u32]);
    let coerced: &[_] = loop {
        match std::hint::black_box(2) {
            1 => break &x,
            2 => break &y,
            _ => (),
        }
    };
    println!("{coerced:?}");
    let labeled: &dyn Debug = 'b: {
        if v.is_empty() {
            break 'b &x;
        }
        &y
    };
    println!("{labeled:?}");
    let o = std::process::Output { status: Default::default(), stdout: b"out".to_vec(), stderr: vec![0xff] };
    println!("{o:?}");
}
