use itertools::{EitherOrBoth, Itertools, MinMaxResult};

fn main() {
    let v = vec![5, 1, 4, 1, 5, 9, 2, 6, 5, 3];
    println!("{}", v.iter().join(","));
    println!("{:?}", v.iter().unique().collect::<Vec<_>>());
    println!("{:?}", v.iter().sorted().dedup().collect::<Vec<_>>());
    println!("{:?}", v.iter().tuple_windows::<(_, _)>().filter(|(a, b)| a < b).count());
    println!("{:?}", v.chunks(3).map(|c| c.iter().sum::<i32>()).collect_vec());
    println!("{:?}", (1..4).cartesian_product("ab".chars()).collect_vec());
    println!("{:?}", v.iter().copied().minmax());
    if let MinMaxResult::MinMax(a, b) = v.iter().minmax_by_key(|x| (**x as i32 - 4).abs()) {
        println!("{a} {b}");
    }
    let groups = v.iter().copied().into_group_map_by(|x| x % 3);
    for k in groups.keys().sorted() {
        println!("{k}: {:?}", groups[k]);
    }
    for e in [1, 2, 3].iter().zip_longest(["a", "b"].iter()) {
        match e {
            EitherOrBoth::Both(a, b) => println!("both {a} {b}"),
            EitherOrBoth::Left(a) => println!("left {a}"),
            EitherOrBoth::Right(b) => println!("right {b}"),
        }
    }
    println!("{:?}", (0..10).step_by(3).interleave(100..103).collect_vec());
    println!("{:?}", "hello world".split(' ').map(str::len).fold1(|a, b| a * b));
    println!("{:?}", v.iter().positions(|&x| x == 5).collect_vec());
    println!("{:?}", (1..=4).permutations(2).count());
    println!("{:?}", (1..=5).combinations(3).map(|c| c.iter().product::<i32>()).max());
    let (even, odd): (Vec<i32>, Vec<i32>) = v.iter().partition_map(|&x| {
        if x % 2 == 0 { itertools::Either::Left(x) } else { itertools::Either::Right(x) }
    });
    println!("{even:?} {odd:?}");
    println!("{}", (1..=3).map(|i| format!("<{i}>")).format_with("-", |s, f| f(&s)));
}
