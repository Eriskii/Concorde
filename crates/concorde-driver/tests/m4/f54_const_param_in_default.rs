// A default that mentions a const parameter (`T = [u8; N]`, `const B: usize = A`) gets a copy per use site that reads the
// use site's const argument (concorde-ty `inst.metal` copies array lengths and const arguments that are literals or
// paths, `lower.metal` reads them through `env_arg`): `Foo<10>` is `Foo<10, [u8; 10]>`, it was
// `Foo<10, {unsupported:default-params}>` (tests/ui const-generics/defaults/const-param-in-ty-defaults, which still
// infers `N` through `[u8; N]: PartialEq<[i32; 10]>`: not done).
struct Foo<const N: usize, T = [u8; N]>(T);

impl<const N: usize> Foo<N> {
    fn new() -> Self {
        Foo([7; N])
    }
    fn len(&self) -> usize {
        std::mem::size_of::<T2<N>>()
    }
}

type T2<const M: usize> = [u16; M];

struct Bar<const A: usize, const B: usize = A>([u8; A], [u8; B]);

fn takes(f: Foo<3>) -> [u8; 3] {
    f.0
}

fn main() {
    let f: Foo<10> = Foo::new();
    assert_eq!(f.0, [7; 10]);
    println!("{:?} {}", takes(Foo::new()), f.len());
    let b: Bar<2> = Bar([1, 2], [3, 4]);
    println!("{:?} {:?}", b.0, b.1);
}
