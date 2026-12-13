// Impl headers whose array lengths a macro writes as `$n - 1` and `$n / 2` with `$n` an `expr` fragment, 32 deep
// (rand's `impl<T> Fill for [T; $n] where [T]: Fill`, without `min_const_gen`): the length's tokens have invisible
// groups, which the header's literal evaluation read as empty words, so every such impl kept the error const and
// `rng.fill(&mut [0u8; 8])` failed with "cannot resolve rand::rng::Fill::try_fill <[u8; 8], StdRng>". The groups are
// parentheses now; the impl's `&mut self` and `self[..]` take the evaluated length.
trait Fill {
    fn try_fill<R: ?Sized>(&mut self, r: &mut R) -> u32;
}
impl Fill for [u8] {
    fn try_fill<R: ?Sized>(&mut self, _r: &mut R) -> u32 {
        self.len() as u32
    }
}
macro_rules! impl_fill_arrays {
    ($n:expr,) => {};
    ($n:expr, $N:ident) => {
        impl<T> Fill for [T; $n] where [T]: Fill {
            fn try_fill<R: ?Sized>(&mut self, r: &mut R) -> u32 {
                self[..].try_fill(r) + 1000
            }
        }
    };
    ($n:expr, $N:ident, $($NN:ident,)*) => {
        impl_fill_arrays!($n, $N);
        impl_fill_arrays!($n - 1, $($NN,)*);
    };
    (!div $n:expr,) => {};
    (!div $n:expr, $N:ident, $($NN:ident,)*) => {
        impl_fill_arrays!($n, $N);
        impl_fill_arrays!(!div $n / 2, $($NN,)*);
    };
}
impl_fill_arrays!(32, N,N,N,N,N,N,N,N,N,N,N,N,N,N,N,N,N,N,N,N,N,N,N,N,N,N,N,N,N,N,N,N,N,);
impl_fill_arrays!(!div 4096, N,N,N,N,N,N,N,);

fn fill<T: Fill + ?Sized>(d: &mut T) -> u32 {
    let mut x = 5u8;
    d.try_fill(&mut x)
}

fn main() {
    let mut b = [0u8; 8];
    println!("{}", fill(&mut b));
    let mut c = [0u8; 32];
    println!("{}", fill(&mut c));
    let mut d = [0u8; 0];
    println!("{}", fill(&mut d));
    let mut e = vec![0u8; 1024];
    let a: &mut [u8; 1024] = (&mut e[..]).try_into().unwrap();
    println!("{}", fill(a));
    let mut f = vec![0u8; 4096];
    let a: &mut [u8; 4096] = (&mut f[..]).try_into().unwrap();
    println!("{}", fill(a));
    println!("{}", fill(&mut b[..3]));
}
