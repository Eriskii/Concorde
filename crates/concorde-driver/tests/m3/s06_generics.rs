// docs/SIZING.md "generics": generic fns and structs, trait bounds, associated types, impl Trait.
use std::fmt::Display;
use std::ops::Add;

#[derive(Debug, Clone, Copy, PartialEq)]
struct P<T> {
    x: T,
    y: T,
}

impl<T: Add<Output = T>> Add for P<T> {
    type Output = P<T>;
    fn add(self, o: P<T>) -> P<T> {
        P { x: self.x + o.x, y: self.y + o.y }
    }
}

fn largest<T: PartialOrd + Copy>(v: &[T]) -> T {
    let mut m = v[0];
    for &e in v {
        if e > m {
            m = e;
        }
    }
    m
}

fn describe<T: Display>(items: &[T]) -> String {
    items.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(",")
}

fn evens(n: u32) -> impl Iterator<Item = u32> {
    (0..n).filter(|x| x % 2 == 0)
}

struct Stack<T> {
    items: Vec<T>,
}

impl<T: Clone> Stack<T> {
    fn new() -> Self {
        Stack { items: Vec::new() }
    }
    fn push(&mut self, t: T) {
        self.items.push(t);
    }
    fn peek(&self) -> Option<T> {
        self.items.last().cloned()
    }
}

fn main() {
    let a = P { x: 1, y: 2 } + P { x: 10, y: 20 };
    let b = P { x: 1.5, y: 2.5 } + P { x: 0.25, y: 0.25 };
    println!("{:?} {:?} {}", a, b, a == P { x: 11, y: 22 });
    println!("{} {} {}", largest(&[3, 9, 2]), largest(&[1.5, -2.0]), largest(&['x', 'b']));
    println!("{}", describe(&[1u8, 2, 3]));
    println!("{:?}", evens(10).collect::<Vec<_>>());
    let mut s: Stack<String> = Stack::new();
    s.push("one".to_string());
    s.push("two".to_string());
    println!("{:?} {}", s.peek(), s.items.len());
}
