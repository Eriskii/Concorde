// A method called on a `dyn` value gets the trait's const arguments from the object type: the selection of
// `dyn Foo<N>: Foo<?M>` takes the object candidate, whose trait ref now binds the checker's const variables (only an
// impl's or a where-clause's did), so `v.test()` in `fn use_dyn<const N: usize>(v: &dyn Foo<N>)` has `[u8; N]` with
// the instance's `N` instead of the error const (tests/ui `const-generics/generic_const_exprs/dyn-compatibility-ok.rs`
// without the feature). A supertrait's const arguments too.

trait Foo<const N: usize> {
    fn test(&self) -> [u8; N];
    fn n(&self) -> usize {
        N
    }
}

impl<const N: usize> Foo<N> for () {
    fn test(&self) -> [u8; N] {
        [7; N]
    }
}

impl Foo<2> for u32 {
    fn test(&self) -> [u8; 2] {
        [*self as u8, 1]
    }
}

trait Bar<const K: u8>: Foo<4> {
    fn k(&self) -> u8 {
        K
    }
}

impl Foo<4> for char {
    fn test(&self) -> [u8; 4] {
        let mut b = [0; 4];
        self.encode_utf8(&mut b);
        b
    }
}

impl Bar<9> for char {}

fn use_dyn<const N: usize>(v: &dyn Foo<N>) -> usize {
    let a = v.test();
    a.iter().map(|&x| x as usize).sum::<usize>() + v.n() * 100
}

fn use_bar<const K: u8>(v: &dyn Bar<K>) -> (u8, [u8; 4], usize) {
    (v.k(), v.test(), v.n())
}

fn main() {
    println!("{}", use_dyn::<3>(&()));
    println!("{}", use_dyn(&5u32));
    let b: Box<dyn Foo<5>> = Box::new(());
    println!("{:?} {}", b.test(), b.n());
    println!("{:?}", use_bar(&'é'));
}
