use tinyvec::{array_vec, tiny_vec, ArrayVec, TinyVec};

fn main() {
    let mut a: ArrayVec<[u16; 6]> = array_vec!(3, 1, 2);
    a.push(9);
    a.sort();
    println!("{a:?} len={} cap={}", a.len(), a.capacity());
    println!("{:?}", a.try_push(7));
    let mut t: TinyVec<[u8; 4]> = tiny_vec!(1, 2, 3);
    println!("{:?} inline={}", t, t.is_inline());
    t.extend([4, 5, 6]);
    println!("{:?} inline={}", t, t.is_inline());
    t.retain(|x| *x != 2);
    let removed = t.remove(0);
    println!("{:?} {}", t, removed);
    let d: Vec<u8> = t.drain(..2).collect();
    println!("{d:?} {t:?}");
}
