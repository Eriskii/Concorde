// `&` of a constant is promoted to a static wherever it stands (rustc's promotion), also when an element is a string
// literal (coerced with a reborrow, `&*"x"`) or a nested shared borrow: `&["helper"]` in a block, under an annotated
// `let`, bound and pushed into a vector that outlives the block, was a frame temporary that dangled. And an element of a
// tuple passed as an argument is a coercion site to the parameter's type: `take((0u8, &[7, 8]))` against
// `(u8, &[u32])` unsizes the element (the argument was a `(u8, &[u32; 2])` read as the other: a crash).
fn keep(v: &mut Vec<&'static [&'static str]>, a: &'static [&'static str]) {
    v.push(a);
}

fn in_block(v: &mut Vec<&'static [&'static str]>) {
    {
        let a: &'static [&'static str] = &["empty_helper"];
        keep(v, a);
    }
    {
        let a: &'static [&'static str] = &[];
        keep(v, a);
    }
}

fn direct(v: &mut Vec<&'static [&'static str]>) {
    keep(v, &["direct", "two"]);
}

fn lister(f: &mut dyn FnMut(u8, &'static [&'static str])) {
    {
        let a: &'static [&'static str] = &["panic_helper"];
        f(0, a);
    }
    {
        let a: &'static [&'static str] = &["identity_helper"];
        f(1, a);
    }
}

fn nested() -> &'static [&'static [u32]] {
    let n: &'static [&'static [u32]] = &[&[1, 2], &[3]];
    n
}

fn take(t: (u8, &[u32])) -> usize {
    t.0 as usize + t.1.len()
}

fn main() {
    let mut v = Vec::new();
    in_block(&mut v);
    direct(&mut v);
    let mut w = Vec::new();
    lister(&mut |k, a| w.push((k, a)));
    // Something that reuses the stack the blocks above ran on.
    let noise: [u64; 64] = std::array::from_fn(|i| i as u64 * 0x0101_0101);
    println!("{}", noise.iter().sum::<u64>());
    println!("{v:?}");
    println!("{w:?}");
    println!("{:?}", nested());
    let x = 7u32;
    println!("{} {}", take((0u8, &[x, 8])), take((1u8, &[7, 8, 9])));
    let mut pairs: Vec<(u8, &'static [&'static str])> = Vec::new();
    pairs.push((2, &[]));
    pairs.push((0, &["empty_helper"]));
    for (a, c) in &pairs {
        println!("{a} {c:?}");
    }
}
