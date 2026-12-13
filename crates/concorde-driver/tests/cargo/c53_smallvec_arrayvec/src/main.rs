use arrayvec::{ArrayString, ArrayVec};
use smallvec::{smallvec, SmallVec};
use std::io::Write;

#[derive(Debug, Clone, PartialEq)]
struct Big([u64; 3]);

fn main() {
    let mut v: SmallVec<[u32; 4]> = smallvec![1, 2, 3];
    println!("{:?} spilled={} size={}", v, v.spilled(), std::mem::size_of::<SmallVec<[u32; 4]>>());
    v.extend(4..8);
    println!("{:?} spilled={} cap>={}", v, v.spilled(), v.capacity() >= 7);
    v.retain(|x| *x % 2 == 1);
    v.shrink_to_fit();
    println!("{:?} spilled={}", v, v.spilled());
    let mut b: SmallVec<[Big; 2]> = SmallVec::new();
    b.push(Big([1, 2, 3]));
    b.insert(0, Big([9; 3]));
    println!("{:?}", b.drain(..).rev().collect::<Vec<_>>());
    let mut w: SmallVec<[u8; 8]> = SmallVec::new();
    write!(w, "abc{}", 12345).unwrap();
    println!("{:?}", std::str::from_utf8(&w));
    let s: SmallVec<[String; 1]> = ["a", "b"].iter().map(|s| s.to_string()).collect();
    println!("{:?}", s);
    println!("{}", s.into_vec().len());
    let mut a: ArrayVec<i16, 5> = ArrayVec::new();
    for i in 0..7 {
        if let Err(e) = a.try_push(i * 3) {
            println!("full at {} ({e})", e.element());
        }
    }
    println!("{:?} {} {}", a, a.is_full(), a.remaining_capacity());
    a.swap_remove(1);
    println!("{:?} {:?}", a, a.clone().into_inner());
    let mut st = ArrayString::<12>::new();
    st.push_str("hello");
    println!("{st} {:?}", st.try_push_str(" world!!"));
    let arr: [u8; 3] = ArrayVec::from_iter([7u8, 8, 9]).into_inner().unwrap();
    println!("{:?}", arr);
}
