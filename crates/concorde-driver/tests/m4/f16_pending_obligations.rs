// Nested obligations and where-clauses (TYPES.md rules 63-68): an obligation whose impl parameters only a later
// binding determines stays pending (the literals of `assert_eq!(&v.borrow()[..], [..])` are `u32`, not `i32`);
// `Trait::<A>::method` takes `A` from the path; a where-clause beats an associated type's item bound (`try_collect`,
// `try_find`, `try_reduce`); an `impl Trait` parameter is `Sized` (adapters over it have their methods); a trait's
// const parameter in a method probe; a pattern naming an absent variant never matches (`array::from_fn`).
#![feature(iterator_try_collect, try_find, iterator_try_reduce, extend_one, str_from_utf16_endian)]
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};

fn fill(log: &RefCell<Vec<u32>>) {
    log.borrow_mut().push(50000001);
    log.borrow_mut().push(4000000000);
}

trait Ext<A> {
    fn er(&mut self, n: usize) -> usize;
}
struct M<K>(K);
impl<K> Ext<(K, u8)> for M<K> {
    fn er(&mut self, n: usize) -> usize {
        n + 1
    }
}
impl<'a, K: Copy> Ext<(&'a K, &'a u8)> for M<K> {
    fn er(&mut self, n: usize) -> usize {
        Ext::<(K, u8)>::er(self, n) * 10
    }
}

fn rw<T>(n: usize, g: impl FnMut() -> T) -> Vec<T> {
    std::iter::repeat_with(g).take(n).collect()
}
fn weighted(it: impl Iterator<Item = u8>) -> usize {
    let mut s = 0;
    it.enumerate().for_each(|(i, x)| s += i * x as usize);
    s
}

trait Chunk<T, const N: usize>: Iterator<Item = T> {
    fn chunk(&mut self) -> [Option<T>; N];
}
impl<I: Iterator<Item = T>, T, const N: usize> Chunk<T, N> for I {
    fn chunk(&mut self) -> [Option<T>; N] {
        std::array::from_fn(|_| self.next())
    }
}
fn first_two<T>(iter: &mut impl Iterator<Item = T>) -> [Option<T>; 2] {
    iter.chunk()
}

enum Never {}
fn ok_unit(n: usize) -> Result<(), Never> {
    if n > 100 {
        loop {}
    }
    Ok(())
}

fn main() {
    let log = RefCell::new(vec![]);
    fill(&log);
    assert_eq!(&log.borrow()[..], [50000001, 4000000000]);
    println!("log {:?}", log.borrow());

    let mut m = M(5i32);
    println!("ext {}", Ext::<(&i32, &u8)>::er(&mut m, 3));

    let mut map: HashMap<u8, u8> = HashMap::new();
    Extend::<(&u8, &u8)>::extend_reserve(&mut map, 8);
    map.extend([(&1, &2)]);
    let mut set: HashSet<u8> = HashSet::new();
    Extend::<&u8>::extend_reserve(&mut set, 4);
    set.extend([3u8].iter());
    println!("map {:?} set {:?}", map.get(&1), set.contains(&3));

    let r: Result<Vec<i32>, String> = ["1", "2", "3"].iter().map(|s| s.parse::<i32>().map_err(|e| e.to_string())).try_collect();
    println!("try_collect {:?}", r);
    let bad: Option<Vec<u8>> = [Some(1u8), None, Some(3)].into_iter().try_collect();
    println!("try_collect none {:?}", bad);
    let found = [1, 2, 3, 4].into_iter().try_find(|&x| if x > 10 { Err(x) } else { Ok(x % 2 == 0) });
    println!("try_find {:?}", found);
    let sum = [1u32, 2, 3].into_iter().try_reduce(|a, b| a.checked_add(b));
    println!("try_reduce {:?}", sum);

    let mut k = 0;
    println!("rw {:?}", rw(3, || {
        k += 2;
        k
    }));
    println!("weighted {}", weighted([1u8, 2, 3].into_iter()));

    let mut it = [7u8, 8, 9].into_iter();
    println!("chunk {:?} then {:?}", first_two(&mut it), it.next());

    match ok_unit(3) {
        Err(_) => println!("never printed"),
        Ok(()) => println!("ok arm"),
    }
    match ok_unit(4) {
        Err(e) => match e {},
        Ok(()) => println!("ok arm 2"),
    }
    let sq: [usize; 5] = std::array::from_fn(|i| i * i);
    println!("from_fn {:?}", sq);

    let le = String::from_utf16le(&[0x68, 0, 0x69, 0]).unwrap();
    let be = String::from_utf16be(&[0, 0x6f, 0, 0x6b]).unwrap();
    println!("utf16 {le} {be}");
}
