use heapless::{String as HString, Vec as HVec};
use serde::{Deserialize, Serialize};

#[derive(Debug, Serialize, Deserialize, PartialEq)]
struct Reading {
    id: u16,
    temps: Vec<i32>,
    label: String,
    flag: Option<bool>,
    kind: Kind,
}

#[derive(Debug, Serialize, Deserialize, PartialEq)]
enum Kind {
    A,
    B(u64),
    C { x: i8 },
}

fn main() {
    let r = Reading { id: 513, temps: vec![-40, 0, 300, 70000], label: "sensor".into(), flag: Some(true), kind: Kind::B(1 << 33) };
    let bytes = postcard::to_allocvec(&r).unwrap();
    println!("{} {:?}", bytes.len(), bytes);
    let back: Reading = postcard::from_bytes(&bytes).unwrap();
    println!("{:?} {}", back, back == r);
    let mut buf = [0u8; 64];
    let used = postcard::to_slice(&Kind::C { x: -5 }, &mut buf).unwrap();
    println!("{:?}", used);
    println!("{:?}", postcard::from_bytes::<Kind>(&[2, 9]));
    println!("{:?}", postcard::from_bytes::<Reading>(&bytes[..3]).is_err());
    let mut v: HVec<u32, 4> = HVec::new();
    for i in 0..6 {
        println!("push {i}: {:?}", v.push(i * i));
    }
    println!("{:?} {} {}", v, v.len(), v.capacity());
    let mut s: HString<8> = HString::new();
    println!("{:?} {:?}", s.push_str("hello"), s.push_str("world"));
    println!("{s}");
    let mut q: heapless::Deque<u8, 3> = heapless::Deque::new();
    for i in 0..4 {
        let _ = q.push_back(i);
    }
    q.pop_front();
    println!("{:?}", q.iter().collect::<Vec<_>>());
    let mut map: heapless::LinearMap<u8, &str, 4> = heapless::LinearMap::new();
    map.insert(3, "c").unwrap();
    map.insert(1, "a").unwrap();
    println!("{:?} {:?}", map.get(&1), map.keys().collect::<Vec<_>>());
}
