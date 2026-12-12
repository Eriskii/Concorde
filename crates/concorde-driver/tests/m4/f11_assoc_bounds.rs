// Associated-type bounds in where clauses and parameter bounds (`I: Iterator<Item: IntoIterator<IntoIter = U>>`,
// `P: Pattern<Searcher<'a>: Clone>`): user generics that need them, and the std adapters whose impls are written with
// them (Flatten, FlatMap, str's pattern iterators' Clone and DoubleEndedIterator, try_process behind
// `Option`/`Result` collect and sum).
use std::collections::BTreeSet;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::pin::Pin;

fn firsts<I>(it: I) -> Vec<<I::Item as IntoIterator>::Item>
where
    I: Iterator<Item: IntoIterator<Item: Clone + std::fmt::Debug>>,
{
    it.filter_map(|x| x.into_iter().next()).collect()
}

fn dup_all<T: Iterator<Item: Clone>>(t: T) -> Vec<(T::Item, T::Item)> {
    t.map(|x| (x.clone(), x)).collect()
}

trait Shape {
    type Corner: Copy + Into<f64>;
    fn corners(&self) -> Vec<Self::Corner>;
}
struct Sq(u8);
impl Shape for Sq {
    type Corner = u8;
    fn corners(&self) -> Vec<u8> {
        vec![self.0; 4]
    }
}
fn perimeter<S: Shape<Corner: Into<f64>>>(s: &S) -> f64 {
    s.corners().into_iter().map(Into::into).sum()
}

fn main() {
    let v = vec![vec![3, 4], vec![], vec![5]];
    println!("{:?}", firsts(v.clone().into_iter()));
    // In-place collection (`SourceIter<Source: AsVecIntoIter>`) reuses the source's buffer only where rustc does:
    // the capacity shows it.
    let a: Vec<u64> = vec![1u64, 2, 3, 4].into_iter().filter(|x| *x > 1).collect();
    let b: Vec<u8> = vec![1u32, 2, 3].into_iter().map(|x| x as u8).collect();
    let c: Vec<(u32, u32)> = vec![7u64, 8].into_iter().map(|x| (x as u32, 1)).collect();
    println!("{:?} {} {:?} {} {:?} {}", a, a.capacity(), b, b.capacity(), c, c.capacity());
    println!("{:?}", dup_all("ab".chars()));
    println!("{}", perimeter(&Sq(7)));
    let flat: Vec<i32> = v.iter().flatten().copied().rev().collect();
    println!("{:?} {}", flat, v.iter().flatten().count());
    let fm: Vec<char> = ["ab", "cd"].iter().flat_map(|s| s.chars()).rev().collect();
    println!("{:?}", fm);
    println!("{}", "tab\there \"q\" \u{7f}".escape_debug());
    println!("{:?}", "one two  three".split_whitespace().rev().collect::<Vec<_>>());
    println!("{:?}", "l1\nl2\r\nl3".lines().rev().collect::<Vec<_>>());
    let sp = "a,b,c".split(',');
    let sp2 = sp.clone();
    println!("{:?} {:?}", sp.collect::<Vec<_>>(), sp2.rev().collect::<Vec<_>>());
    println!("{:?}", "x y".split(char::is_whitespace).clone().collect::<Vec<_>>());
    let o: Option<Vec<i32>> = ["1", "2", "3"].iter().map(|s| s.parse().ok()).collect();
    let r: Result<Vec<i32>, _> = ["1", "x"].iter().map(|s| s.parse::<i32>()).collect();
    println!("{:?} {:?}", o, r.is_err());
    let s: Option<i32> = [Some(1), Some(2), Some(3)].into_iter().sum();
    let p: Result<i64, String> = [Ok(2), Ok(5)].into_iter().product();
    let n: Option<u8> = [Some(1u8), None].into_iter().sum();
    println!("{:?} {:?} {:?}", s, p, n);
    let a: BTreeSet<i32> = [1, 2, 3, 4].into_iter().collect();
    let b: BTreeSet<i32> = [3, 4, 5].into_iter().collect();
    let i = a.intersection(&b);
    println!("{:?} {:?}", i.clone().collect::<Vec<_>>(), a.union(&b).clone().count());
    let (x, y) = (Box::new(5), Box::new(9));
    let (px, py) = (Pin::new(&x), Pin::new(&y));
    let mut h = DefaultHasher::new();
    px.hash(&mut h);
    println!("{:?} {:x}", px.cmp(&py), h.finish());
}
