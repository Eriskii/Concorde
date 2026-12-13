// Stack colouring (lower7): functions whose frame objects pass 32 KiB are lowered again with objects that are never
// live at the same time sharing frame room. Large values passed by pointer, returned through sret, built in place,
// moved through `Option` / `Result` and tuples, kept across calls, and borrowed; each checked.

#[derive(Clone, Copy)]
struct Block([u64; 1024]);

fn block(seed: u64) -> Block {
    let mut b = Block([0; 1024]);
    for (i, x) in b.0.iter_mut().enumerate() {
        *x = seed.wrapping_mul(31).wrapping_add(i as u64);
    }
    b
}

fn sum(b: Block) -> u64 {
    b.0.iter().fold(0u64, |a, &x| a.wrapping_add(x))
}

fn sum_ref(b: &Block) -> u64 {
    b.0.iter().fold(0u64, |a, &x| a.wrapping_add(x))
}

fn mix(a: Block, b: Block) -> Block {
    let mut r = a;
    for i in 0..1024 {
        r.0[i] ^= b.0[1023 - i];
    }
    r
}

fn maybe(n: u64) -> Option<Block> {
    if n % 2 == 0 { Some(block(n)) } else { None }
}

fn checked(n: u64) -> Result<Block, (u64, Block)> {
    if n < 5 { Ok(block(n)) } else { Err((n, block(n * 2))) }
}

fn chain(n: u64) -> u64 {
    // Many temporaries of 8 KiB, each live for a short while: they share room when coloured.
    let a = block(n);
    let b = mix(a, block(n + 1));
    let c = mix(b, mix(block(n + 2), block(n + 3)));
    let d = match maybe(n) {
        Some(x) => mix(x, c),
        None => mix(c, block(7)),
    };
    let e = match checked(n) {
        Ok(x) => sum(x),
        Err((k, x)) => k + sum(mix(x, d)),
    };
    let kept = block(n + 10);
    let r = &kept;
    let f = sum(mix(block(n + 4), block(n + 5)));
    let g = (block(n + 6), block(n + 7));
    let h = sum(g.1) ^ sum_ref(&g.0);
    e.wrapping_add(sum(d)).wrapping_add(sum_ref(r)).wrapping_add(f).wrapping_add(h)
}

fn in_loop(n: u64) -> u64 {
    let mut acc = 0u64;
    let mut prev = block(0);
    for i in 0..n {
        let cur = mix(prev, block(i));
        acc = acc.wrapping_add(sum(cur)).wrapping_add(sum(block(i + 100)));
        prev = cur;
    }
    acc ^ sum(prev)
}

fn main() {
    for n in 0..8 {
        println!("{} {}", n, chain(n));
    }
    println!("{}", in_loop(12));
    let t = std::thread::Builder::new().stack_size(8 << 20).spawn(|| chain(3) ^ in_loop(5)).unwrap();
    println!("{}", t.join().unwrap());
}
