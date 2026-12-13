// A slice pattern of fixed length decides an array length that is still a const variable, as rustc's
// `check_array_pat_len` does: `let [_, _] = a.arr` with `arr: [u8; ?N]` makes `N` 2 (tests/ui
// `const-generics/infer_arg_from_pat.rs`), and so does `[a, b]` against what `last_chunk()` / `first_chunk()` return
// (`Option<&[T; ?N]>`, through default binding modes and an explicit `&`).

struct A<const N: usize> {
    arr: [u8; N],
}

impl<const N: usize> A<N> {
    fn new() -> Self {
        A { arr: [7; N] }
    }

    fn value(&self) -> usize {
        N
    }
}

fn split<const N: usize>() -> [usize; N] {
    let mut out = [0; N];
    for (i, x) in out.iter_mut().enumerate() {
        *x = i * 10 + N;
    }
    out
}

fn main() {
    let a = A::new();
    let [x, y] = a.arr;
    println!("{} {} {}", a.value(), x, y);

    let v = [1u16, 2, 3, 4, 5];
    let s: &[u16] = &v;
    if let Some([p, q]) = s.last_chunk() {
        println!("last {p} {q}");
    }
    if let Some(&[p, q, r]) = s.first_chunk() {
        println!("first {p} {q} {r}");
    }
    let [m, n, o, w] = *s.first_chunk().unwrap();
    println!("{m} {n} {o} {w}");

    let [e, f, g] = split();
    println!("{e} {f} {g}");
    match split() {
        [h, i] => println!("{h} {i}"),
    }
}
