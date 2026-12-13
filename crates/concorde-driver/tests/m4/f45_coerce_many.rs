// The arms of an `if` / `match`, the elements of an array and the values of a loop's `break`s decide their type
// together, as rustc's CoerceMany (docs/TYPES.md, rule 259): different fn items and closures without captures merge
// to a fn pointer, `&v` then `&v[..]` to `&[T]` (the earlier arm derefs to the later one), `&s()` then `""` to `&str`
// (the call stays a `String`), `break &x` / `break &y` with arrays of different lengths to the expected `&[T]`.
#![allow(unreachable_code)]

fn s() -> String {
    String::from("owned")
}

fn foo() -> u32 {
    1
}

fn bar() -> u32 {
    2
}

fn add(a: u32, b: u32) -> u32 {
    a + b
}

fn pick(c: bool) -> &'static str {
    let e = if c { &s() } else { "" };
    if e.is_empty() { "empty" } else { "owned" }
}

fn ops(n: u32) -> u32 {
    let f = match n {
        0 => add,
        1 => |a, b| a * b,
        _ => |a: u32, b: u32| a - b,
    };
    f(7, 3)
}

fn main() {
    println!("{} {}", pick(true), pick(false));
    let fs = [foo, bar];
    let g = if fs.len() == 2 { foo } else { bar };
    println!("{} {} {}", fs[0]() + fs[1](), g(), ops(0) + ops(1) + ops(2));
    let v: Vec<u32> = vec![1, 2, 3];
    let r = match v.len() {
        0 => &v,
        1 => return,
        _ => &v[1..],
    };
    println!("{:?}", r);
    let (x, y, z) = ([1u32, 2, 3], [4u32], [0u32; 0]);
    for i in 1..4 {
        let coerced: &[u32] = loop {
            match i {
                1 => break &x,
                2 => break &y,
                _ => break &z,
            }
        };
        println!("{}", coerced.len());
    }
    let w = loop {
        if v.is_empty() {
            break &v[..];
        }
        break &v;
    };
    println!("{:?}", w);
}
