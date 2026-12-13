// Numeric field names in struct literals and patterns (`S { 1: x, 0: y }`, `S { 0: a, .. }`), TYPES.md rule 322: the
// field by position, in the checker and the lowering (literals, patterns, destructuring assignments, drops of the
// fields a literal leaves to its base).
#[derive(Debug)]
struct S(u8, u16);

#[derive(Debug)]
struct D(String, Vec<u8>, String);

enum E {
    V(i32, &'static str),
}

fn main() {
    let s = S { 1: 10, 0: 11 };
    match s {
        S { 0: a, 1: b, .. } => println!("{a} {b}"),
    }
    let S { 1: y, .. } = S { 0: 1, 1: 2 };
    println!("{y}");
    let base = D("base0".to_string(), vec![1, 2], "base2".to_string());
    let d = D { 1: vec![9], ..base };
    println!("{:?}", d);
    let e = E::V { 1: "one", 0: -5 };
    let E::V { 0: n, 1: t } = e;
    println!("{n} {t}");
    let (mut p, mut q) = (0u8, 0u16);
    S { 0: p, 1: q } = S(3, 4);
    println!("{p} {q} {:?}", S { 0: p, 1: q });
}
