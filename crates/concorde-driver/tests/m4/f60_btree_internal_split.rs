// A method probe on a receiver whose type still has unknowns waits when one impl fits it by value only through them
// while another fits it autoref'd (rule 465). alloc's `Handle<.., Internal, Edge>::insert` calls
// `insertion_edge.insert_fit(key, val, edge)` on the `match` of two `Handle::new_edge(..)` arms: it took the leaf
// impl's `insert_fit(self, ..)` over the internal one's `(&mut self, ..)`, so a `BTreeMap` whose internal node split
// (89 sequential keys) lost an edge and crashed (`Command`'s environment map in every build script under Cargo).
use std::collections::{BTreeMap, BTreeSet};
use std::marker::PhantomData;

struct Leaf;
struct Internal;
struct Node<T>(u32, PhantomData<T>);
impl<T> Node<T> {
    fn new(x: u32) -> Self {
        Node(x, PhantomData)
    }
    fn again(&self, add: u32) -> Node<T> {
        Node(self.0 + add, PhantomData)
    }
    fn wrap(n: Node<T>) -> Self {
        n
    }
}
struct Split {
    left: Node<Internal>,
    right: Node<Internal>,
}
impl Node<Leaf> {
    fn fit(self, a: u32) -> u32 {
        self.0 + a
    }
}
impl Node<Internal> {
    fn fit(&mut self, a: u32, b: u32) -> u32 {
        self.0 * 1000 + a + b
    }
}
fn pick(left: bool, x: &Split) -> u32 {
    let mut n = match left {
        true => Node::wrap(x.left.again(0)),
        false => Node::wrap(x.right.again(1)),
    };
    n.fit(1, 2)
}

fn main() {
    let mut m = BTreeMap::new();
    for i in 0..500u64 {
        m.insert(i, i * 2);
    }
    let sum: u64 = m.values().sum();
    println!("{} {} {:?} {:?}", m.len(), sum, m.get(&88), m.range(250..253).collect::<Vec<_>>());
    let mut s: BTreeSet<u32> = (0..2000).map(|i| (i * 7919) % 2003).collect();
    s.retain(|x| x % 3 == 0);
    println!("{} {:?} {:?}", s.len(), s.first(), s.iter().rev().take(3).collect::<Vec<_>>());
    for i in (0..500u64).step_by(2) {
        m.remove(&i);
    }
    println!("{} {:?}", m.len(), m.iter().next_back());
    let sp = Split { left: Node::new(4), right: Node::new(7) };
    println!("{} {}", pick(true, &sp), pick(false, &sp));
    println!("{}", Node::<Leaf>::new(9).fit(1));
}
