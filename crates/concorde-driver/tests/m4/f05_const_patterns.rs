// Constants of aggregate and reference types as patterns (compared by value), byte string literal patterns against
// arrays and slices, float constants, and a match on a scrutinee of type `!`.
#[derive(PartialEq, Eq, Debug, Clone, Copy)]
enum Dir {
    N,
    E,
}

#[derive(PartialEq, Eq)]
struct Foo {
    bar: Option<Dir>,
    baz: (bool, u8),
}

const TT: (bool, bool) = (true, true);
const EAST: Option<Dir> = Some(Dir::E);
const FOO: Foo = Foo { bar: Some(Dir::N), baz: (false, 3) };
const HELLO: &str = "hello";
const R: &u32 = &5;
const BYTES: &[u8] = b"ab";
const HALF: f64 = 0.5;

fn pair(p: (bool, bool)) -> &'static str {
    match p {
        TT => "both",
        _ => "not both",
    }
}

fn word(s: &str) -> u32 {
    match s {
        HELLO => 1,
        "world" => 2,
        _ => 0,
    }
}

fn bytes(b: &[u8]) -> u32 {
    match b {
        b"xyz" => 1,
        BYTES => 2,
        [] => 3,
        _ => 4,
    }
}

fn arr(a: &[u8; 3]) -> bool {
    matches!(a, b"cat")
}

fn never() -> i32 {
    #[allow(unreachable_code)]
    match return 7 {
        2 => 3,
        _ => 4,
    }
}

fn main() {
    println!("{} {}", pair((true, true)), pair((true, false)));
    for d in [Some(Dir::E), Some(Dir::N), None] {
        println!("{}", match d { EAST => "east", None => "none", _ => "other" });
    }
    let f = Foo { bar: Some(Dir::N), baz: (false, 3) };
    let g = Foo { bar: Some(Dir::N), baz: (false, 4) };
    println!("{} {}", matches!(f, FOO), matches!(g, FOO));
    println!("{} {} {}", word("hello"), word("world"), word("x"));
    println!("{}", match &5u32 { R => "five", _ => "no" });
    println!("{} {} {} {}", bytes(b"xyz"), bytes(b"ab"), bytes(b""), bytes(b"q"));
    println!("{} {}", arr(b"cat"), arr(b"dog"));
    for x in [0.5, -0.0, 1.0] {
        println!("{}", match x { HALF => "half", 0.0 => "zero", _ => "other" });
    }
    println!("{}", never());
}
