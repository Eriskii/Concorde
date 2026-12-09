// Type checking: method resolution through autoderef/autoref, overloaded operators, closures, coercions.
use std::ops::Add;

#[derive(Clone, Copy, PartialEq, Debug)]
struct V(i32);

impl Add for V {
    type Output = V;
    fn add(self, o: V) -> V {
        V(self.0 + o.0)
    }
}

fn takes_slice(xs: &[i32]) -> usize {
    xs.len()
}

fn main() {
    let s = String::from("hi");
    let n = s.trim().len(); // String -> str via Deref for `trim`, then `str::len`
    let v = vec![1, 2, 3];
    let first = v[0]; // Index::index on Vec
    let total = V(1) + V(2); // overloaded +
    let arr = [1, 2, 3];
    let m = takes_slice(&arr); // unsize &[i32; 3] -> &[i32]
    let mut count = 0;
    let owned = String::from("moved");
    let mut bump = |k: i32| count += k; // captures `count` by mutable reference
    bump(2);
    let by_move = move || owned.len(); // captures `owned` by value
    let by_ref = || s.len() + n; // captures by shared reference
    println!("{first} {total:?} {m} {} {}", by_move(), by_ref());
    let _: Box<dyn Fn(i32) -> i32> = Box::new(|x| x * 2);
}
