// An item with more than 32 generic parameters (nom's and winnow's tuple impls: `impl<I, A, .., U, E, FnA, .., FnU>
// Tuple<I, (A, .., U), E> for (FnA, .., FnU)`, 44 parameters): the header lowering's identity argument lists had rows
// of 32 elements ("lowering tables still overflow after 4 retries").
trait Parse<I, O> {
    fn parse(&mut self, i: I) -> (I, O);
}

impl<I, O, F: FnMut(I) -> (I, O)> Parse<I, O> for F {
    fn parse(&mut self, i: I) -> (I, O) {
        self(i)
    }
}

trait Tuple<I, O> {
    fn parse_all(&mut self, i: I) -> (I, O);
}

macro_rules! tuple_impl {
    ($($f:ident $o:ident),+) => {
        impl<I, $($o,)+ $($f: Parse<I, $o>,)+> Tuple<I, ($($o,)+)> for ($($f,)+) {
            #[allow(non_snake_case)]
            fn parse_all(&mut self, i: I) -> (I, ($($o,)+)) {
                let ($($f,)+) = self;
                $(let (i, $o) = $f.parse(i);)+
                (i, ($($o,)+))
            }
        }
    };
}

tuple_impl!(FA A, FB B);
tuple_impl!(FA A, FB B, FC C, FD D, FE E, FF F, FG G, FH H, FI II, FJ J, FK K, FL L, FM M, FN N, FO O, FP P, FQ Q,
    FR R, FS S, FT T, FU U);

struct Wide<A, B, C, D, E, F, G, H, I, J, K, L, M, N, O, P, Q, R, S, T, U, V, W, X, Y, Z, A1, B1, C1, D1, E1, F1, G1,
    H1, I1, J1> {
    first: A,
    last: J1,
    rest: (B, C, D, E, F, G, H, I, J, K, L, M, N, O, P, Q, R, S, T, U, V, W, X, Y, Z, A1, B1, C1, D1, E1, F1, G1, H1, I1),
}

impl<A: std::fmt::Debug, B, C, D, E, F, G, H, I, J, K, L, M, N, O, P, Q, R, S, T, U, V, W, X, Y, Z, A1, B1, C1, D1, E1,
    F1, G1, H1, I1, J1: std::fmt::Debug>
    Wide<A, B, C, D, E, F, G, H, I, J, K, L, M, N, O, P, Q, R, S, T, U, V, W, X, Y, Z, A1, B1, C1, D1, E1, F1, G1, H1, I1, J1>
{
    fn ends<Extra: std::fmt::Display>(&self, e: Extra) -> String {
        format!("{:?} .. {:?} ({e})", self.first, self.last)
    }
}

fn digit(i: &str) -> (&str, u32) {
    (&i[1..], i.as_bytes()[0] as u32 - b'0' as u32)
}

fn main() {
    let (rest, (a, b)) = (digit, digit).parse_all("12xyz");
    println!("{rest} {a} {b}");
    let mut p = (digit, digit, digit, digit, digit, digit, digit, digit, digit, digit, digit, digit, digit, digit, digit,
        digit, digit, digit, digit, digit, digit);
    let (rest, all) = p.parse_all("123456789012345678901!");
    println!("{rest} {} {} {} {}", all.0, all.1, all.10, all.20);
    let w = Wide {
        first: "first",
        last: 36u8,
        rest: (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
            31, 32, 33, 34, 35),
    };
    println!("{} {}", w.ends('!'), w.rest.33);
}
