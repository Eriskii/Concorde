use either::Either::{self, Left, Right};

fn parse(s: &str) -> Either<i64, String> {
    match s.parse() {
        Ok(n) => Left(n),
        Err(_) => Right(s.to_uppercase()),
    }
}

fn main() {
    let items: Vec<Either<i64, String>> = ["1", "x", "42", "hello", "-7"].iter().map(|s| parse(s)).collect();
    for e in &items {
        println!("{:?} left={} right={}", e, e.is_left(), e.is_right());
    }
    let (l, r): (Vec<i64>, Vec<String>) = items.iter().cloned().partition_map(|e| e);
    println!("{l:?} {r:?}");
    let total: i64 = items.iter().filter_map(|e| e.as_ref().left().copied()).sum();
    println!("{total}");
    let mapped = items.into_iter().map(|e| e.map_left(|n| n * 2).either(|n| n.to_string(), |s| s + "!"));
    println!("{}", mapped.collect::<Vec<_>>().join(" "));
    let it: Either<std::ops::Range<u32>, std::vec::IntoIter<u32>> = if total > 10 { Left(0..5) } else { Right(vec![9].into_iter()) };
    println!("{:?}", it.collect::<Vec<_>>());
}

trait PartitionMap: Iterator + Sized {
    fn partition_map<A, B, F: FnMut(Self::Item) -> Either<A, B>>(self, mut f: F) -> (Vec<A>, Vec<B>) {
        let (mut a, mut b) = (vec![], vec![]);
        for x in self {
            match f(x) {
                Left(l) => a.push(l),
                Right(r) => b.push(r),
            }
        }
        (a, b)
    }
}
impl<I: Iterator> PartitionMap for I {}
