// A const variable decided by a trait selection or written as `_` (`generic_arg_infer`): `[u8; ?N]: PartialEq<[i32;
// 10]>` selects `impl PartialEq<[U; N]> for [T; N]`, whose `N` the checker's variable could not bind before (the
// solver matched the variable like an error and kept it as the impl's `N`); now a const met later decides the impl's
// parameter, and the goal's variable takes it, also where the other side still holds a type variable (`[0; _] ==
// foo()`: `[?int; ?N]` against `[u8; 3]`). tests/ui `const-generics/defaults/const-param-in-ty-defaults.rs`,
// `generic_arg_infer/array-repeat-expr.rs`, `generic_arg_infer/dont-use-defaults.rs`.

struct Foo<const N: usize, T = [u8; N]>(T);

impl<const N: usize> Foo<N> {
    fn new() -> Self {
        Foo([3; N])
    }
}

struct Bar<const N: usize = 2>;

impl<const N: usize> Bar<N> {
    fn make_arr() -> [(); N] {
        [(); N]
    }
    fn n(&self) -> usize {
        N
    }
}

fn foo() -> [u8; 3] {
    let x: [u8; _] = [5; _];
    x
}

fn sum<const N: usize>(a: [u16; N]) -> (usize, u16) {
    (N, a.iter().sum())
}

fn main() {
    let f = Foo::new();
    println!("{}", f.0 == [3; 10]);
    println!("{} {:?}", f.0.len(), &f.0[..3]);

    assert_eq!([5; _], foo());
    println!("{:?}", foo());

    let [(), (), ()] = Bar::<_>::make_arr();
    let b: Bar<_> = Bar;
    let _: [(); 7] = Bar::<_>::make_arr();
    let c: Bar<5> = b;
    println!("{} {}", c.n(), Bar::<_>::make_arr() == [(); 6]);

    let z = [1u16; _];
    let (n, s) = sum(z);
    let _check: [u16; 4] = z;
    println!("{n} {s}");
}
