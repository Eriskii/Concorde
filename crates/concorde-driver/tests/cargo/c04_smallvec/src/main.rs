use smallvec::{smallvec, SmallVec};

fn main() {
    let mut v: SmallVec<[u32; 4]> = SmallVec::new();
    for i in 0..3 {
        v.push(i * 10);
    }
    println!("{:?} spilled={} cap={}", v, v.spilled(), v.capacity());
    for i in 3..9 {
        v.push(i * 10);
    }
    println!("{:?} spilled={} len={}", v, v.spilled(), v.len());
    v.retain(|x| *x % 20 == 0);
    v.insert(1, 7);
    println!("{:?}", v);
    let w: SmallVec<[String; 2]> = smallvec!["a".to_string(), "bb".to_string(), "ccc".to_string()];
    let total: usize = w.iter().map(|s| s.len()).sum();
    println!("{} {}", w.join("-"), total);
    let mut x: SmallVec<[u8; 8]> = SmallVec::from_slice(b"hello");
    x.extend_from_slice(b" world");
    x.truncate(8);
    println!("{}", String::from_utf8_lossy(&x));
    let d = x.drain(1..3).collect::<Vec<_>>();
    println!("{:?} {:?}", d, x.into_vec());
}
