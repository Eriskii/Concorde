// A `let` without an initializer whose pattern is a struct, tuple-struct, slice or reference pattern (memoffset's
// field check writes `let $type { $field: _, .. };`): its bindings, often none, are declared uninitialized (the
// lowering accepted only identifiers, tuples, parentheses, wildcards and or-patterns).
struct Foo {
    a: u32,
    b: (u8, u16),
}
struct T2(u8, u64);

macro_rules! field_check {
    ($type:path, $field:tt) => {
        #[allow(clippy::unneeded_field_pattern)]
        let $type { $field: _, .. };
    };
}

fn main() {
    field_check!(Foo, b);
    let Foo { a: _, .. };
    let T2(_, _);
    let (x, Foo { a: y, .. });
    x = 3u8;
    y = 4;
    let T2(p, q);
    p = 9;
    q = 10;
    let f = Foo { a: 1, b: (2, 3) };
    println!("{} {} {} {} {}", x, y, f.a + f.b.0 as u32 + f.b.1 as u32, T2(1, 2).1, p as u64 + q);
}
