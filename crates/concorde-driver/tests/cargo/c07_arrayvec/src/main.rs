use arrayvec::{ArrayString, ArrayVec};

fn main() {
    let mut v = ArrayVec::<i32, 5>::new();
    for i in 0..7 {
        match v.try_push(i * i) {
            Ok(()) => {}
            Err(e) => println!("full at {} (element {})", i, e.element()),
        }
    }
    println!("{:?} len={} cap={} full={}", v, v.len(), v.capacity(), v.is_full());
    v.swap_remove(1);
    v.pop();
    println!("{:?}", v);
    let inner = v.clone().into_inner();
    println!("{:?}", inner.err().map(|e| e.len()));
    let mut s = ArrayString::<16>::new();
    s.push_str("hello");
    s.push(' ');
    println!("{:?} {}", s.try_push_str("world, too long!"), s);
    s.push_str("there");
    println!("{} {}", s, s.len());
    let a: ArrayVec<u8, 4> = [1, 2, 3, 4].into();
    println!("{:?} {}", a.into_inner().unwrap(), std::mem::size_of::<ArrayVec<u8, 4>>());
}
