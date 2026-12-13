// An `expr` fragment ends before an invisible group that follows a complete operand (rustc's parser takes no invisible
// delimiter for a call's parentheses): in rand's `impl_fill_arrays!(!div $n / 2, ..)` the input `!div <$n> / 2` does
// not match the `($n:expr, ..)` arms (their `$n` would be `!div`, then a group where a `,` must come), and the
// `(!div $n:expr, ..)` arm takes it. The scan took `div <$n>` for a call, so `$n:expr` matched `!div($n) / 2` and
// rand's `[T; 2048]` .. `[T; 64]` impls of `Fill` had lengths nothing could evaluate.
macro_rules! halves {
    ($n:expr,) => {};
    ($n:expr, $N:ident) => {
        println!("plain {} = {}", stringify!($n), $n);
    };
    ($n:expr, $N:ident, $($NN:ident,)*) => {
        halves!($n, $N);
        halves!($n - 1, $($NN,)*);
    };
    (!div $n:expr,) => {};
    (!div $n:expr, $N:ident, $($NN:ident,)*) => {
        halves!($n, $N);
        halves!(!div $n / 2, $($NN,)*);
    };
}

macro_rules! exprs {
    ($($e:expr)*) => {
        $(println!("expr {}", $e);)*
    };
}

// Two interpolated expressions in a row are two expressions (`<x> <x>`), a literal before one too.
macro_rules! pass {
    ($e:expr) => {
        exprs!($e $e 1 $e);
    };
}

fn main() {
    halves!(!div 64, N, N, N, N,);
    halves!(4, N, N, N,);
    let x = 7;
    exprs!(x 2 3);
    pass!(x);
    pass!(x + 1);
}
