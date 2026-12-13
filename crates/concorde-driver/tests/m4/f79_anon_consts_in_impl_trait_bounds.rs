// Array lengths and const arguments in the bounds of a return-position `impl Trait`, and in the bindings of a `dyn`
// in a signature, are anonymous consts of the fn (they kept the header lowering's error const: "layout of [();
// {unsupported:const-expr}]"), also with a closure inside (tests/ui `impl-trait/closure-in-impl-trait.rs`) and generic
// over the fn's parameters. (`foo` and `bar` have an item inside, whose value is not needed here: an item declared in
// a signature's anonymous const has no def yet, tests/ui `impl-trait/nesting.rs`.)
#![allow(unused_must_use)]

fn bug<T>() -> impl Iterator<Item = [(); { |x: u32| { x }; 4 }]> {
    std::iter::once([(); 4])
}

fn ok<T>() -> Box<dyn Iterator<Item = [(); { |x: u32| { x }; 4 }]>> {
    Box::new(std::iter::empty())
}

fn foo<T>(t: T) -> impl Into<[T; { const FOO: usize = 1; FOO }]> {
    [t]
}

fn bar() -> impl Into<[u8; { const FOO: usize = 1; FOO }]> {
    [99]
}

const W: usize = 3;

fn sized<T: Default + Copy>() -> impl Iterator<Item = [T; W * 2]> {
    std::iter::repeat([T::default(); W * 2]).take(2)
}

fn main() {
    for _item in ok::<u32>() {}
    for item in bug::<u32>() {
        println!("{}", item.len());
    }
    let a: [u16; 1] = foo(7u16).into();
    let b: [u8; 1] = bar().into();
    println!("{a:?} {b:?}");
    for x in sized::<u8>() {
        println!("{x:?}");
    }
}
