use rayon::prelude::*;

fn fib(n: u32) -> u64 {
    if n < 2 { n as u64 } else { fib(n - 1) + fib(n - 2) }
}

fn main() {
    let v: Vec<u64> = (1..=100_000).collect();
    let s: u64 = v.par_iter().map(|x| x * x % 7).sum();
    println!("sum {s}");
    let mut w: Vec<i32> = (0..10_000).map(|i| (i * 7919) % 10007).collect();
    w.par_sort();
    println!("sorted {:?} .. {:?}", &w[..5], &w[w.len() - 5..]);
    let mut u = w.clone();
    u.par_sort_unstable_by(|a, b| b.cmp(a));
    println!("desc {:?}", &u[..3]);
    let evens: Vec<u32> = (0..30u32).into_par_iter().filter(|x| x % 2 == 0).collect();
    println!("{:?}", evens);
    let (a, b) = rayon::join(|| fib(20), || fib(21));
    println!("join {a} {b}");
    let words = vec!["apple", "banana", "cherry", "date"];
    let lens: Vec<usize> = words.par_iter().map(|w| w.len()).collect();
    println!("{:?}", lens);
    println!("{:?} {:?}", v.par_iter().copied().max(), v.par_iter().position_any(|&x| x == 500));
    let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
    let r = pool.install(|| (0..1000).into_par_iter().map(|x| x as u64).sum::<u64>());
    println!("pool {r} threads {}", pool.current_num_threads());
    let mut chunks = vec![0u8; 32];
    chunks.par_chunks_mut(8).enumerate().for_each(|(i, c)| c.iter_mut().for_each(|b| *b = i as u8));
    println!("{:?}", chunks);
    let mut out = vec![0; 4];
    rayon::scope(|s| {
        for (i, o) in out.iter_mut().enumerate() {
            s.spawn(move |_| *o = i * 10);
        }
    });
    println!("{:?}", out);
    let joined: String = words.par_iter().map(|s| s.to_uppercase()).collect::<Vec<_>>().join("-");
    println!("{joined}");
    let count = (0..1_000u32).into_par_iter().filter(|x| x.count_ones() == 3).count();
    let red = (1..=10u64).into_par_iter().reduce(|| 1, |a, b| a * b);
    println!("count {count} product {red}");
    let (l, r): (Vec<u32>, Vec<u32>) = (0..10u32).into_par_iter().partition(|x| *x < 4);
    println!("{:?} {:?}", l, r);
}
