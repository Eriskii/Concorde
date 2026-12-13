// References to arrays of different lengths as `if` / `match` arms meet in the expected type (rustc's `CoerceMany`
// towards the expectation): serde_json's `writer.write_all(if first { b"\n" } else { b",\n" })` wrote one byte of
// `",\n"` (the arms had taken the first arm's `&[u8; 1]`).
use std::io::Write;

fn sep(w: &mut Vec<u8>, first: bool) -> std::io::Result<()> {
    w.write_all(if first { b"\n" } else { b",\n" })
}

fn take(x: &[u8]) -> usize {
    x.len()
}

fn main() {
    let mut v = vec![];
    sep(&mut v, true).unwrap();
    sep(&mut v, false).unwrap();
    println!("{:?}", v);
    let c = std::env::args().count() > 5;
    println!("{} {}", take(if c { b"ab" } else { b"xyz" }), take(if !c { b"ab" } else { b"xyz" }));
    let r: &[u8] = match c {
        true => b"1",
        false => b"22",
    };
    println!("{:?}", r);
}
