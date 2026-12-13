// `type_ascribe!(e, T)` (type_ascription; tests/ui `type/type-ascription.rs`, `mir/mir_ascription_coercion.rs`,
// `consts/const_in_pattern/accept_structural.rs`): core's `macro type_ascribe` is builtin syntax, expanded to
// `(e) as T` and flattened by the checker into a parenthesized `e` of type `T` (`E_PAREN` with `F_ASCRIBE`): `e`
// is inferred from `T`, stays a place (`type_ascribe!(v, Vec<u8>) = ..`), and the result coerces where it is used.
// Failed before: "checker: E_BUILTIN" (`builtin # type_ascribe(..)` was an unparsed token tree).
#![feature(type_ascription)]

const C1: u8 = type_ascribe!(10, u8);
const C2: [u8; type_ascribe!(2, usize)] = [1, 2];

#[derive(PartialEq, Eq, Debug, Clone, Copy)]
struct S {
    a: u8,
}

const NONE_S: Option<S> = type_ascribe!(None, Option<S>);

fn main() {
    let x: i32 = type_ascribe!(C1.into(), i32);
    println!("{x} {}", C2.len());
    let arr = &[1u8, 2, 3];
    let mut v = type_ascribe!(arr.iter().cloned().collect(), Vec<_>);
    v.push(4);
    println!("{v:?}");
    let a = type_ascribe!(1, u8);
    let b = type_ascribe!(a.into(), u16);
    println!("{} {} {}", v[type_ascribe!(a.into(), usize)], std::mem::size_of_val(&a), std::mem::size_of_val(&b));
    let mut w = Vec::new();
    type_ascribe!(w, Vec<u8>) = vec![7, 8];
    println!("{w:?}");
    let s = S { a: type_ascribe!(3, u8) };
    type_ascribe!(s, S);
    let y: &[i32] = type_ascribe!(&[1, 2, 3], &[i32; 3]);
    println!("{} {:?}", y.len(), s);
    match Some(S { a: 1 }) {
        NONE_S => println!("none"),
        Some(t) => println!("some {}", type_ascribe!(t.a, u8) + 1),
    }
}
