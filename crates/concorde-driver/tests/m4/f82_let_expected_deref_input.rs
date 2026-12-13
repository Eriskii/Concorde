// A generic call whose output is the pointee of a reference input (`mem::take(dest: &mut T) -> T`,
// `Clone::clone(&self) -> Self`) takes `T` from a `let` annotation when the argument only derefs to it, as rustc's
// expected inputs for the expected output do: `let b: Big = mem::take(&mut n.left)` with `left: Box<Big>` takes the
// `Big` out of the box. `T` was the box, and the returned box pointer was read as a `Big` (garbage, or a crash).
use std::mem;
use std::rc::Rc;

#[derive(Debug, Default, Clone, PartialEq)]
struct Big(u64, u64, u64);

struct Node {
    left: Box<Big>,
    names: Box<Vec<String>>,
}

fn main() {
    let mut n = Node { left: Box::new(Big(1, 2, 3)), names: Box::new(vec!["a".to_string(), "b".to_string()]) };
    let b: Big = mem::take(&mut n.left);
    println!("{:?} {:?}", b, n.left);
    n.left = Box::new(Big(4, 5, 6));
    let c: Big = Clone::clone(&n.left);
    println!("{:?} {:?}", c, n.left);
    let names: Vec<String> = (mem::replace(&mut n.names, vec!["c".to_string()]));
    println!("{:?} {:?}", names, n.names);
    let boxed_rc: Box<Rc<Big>> = Box::new(Rc::new(Big(7, 8, 9)));
    let inner: Rc<Big> = Clone::clone(&boxed_rc);
    let same: Box<Rc<Big>> = Clone::clone(&boxed_rc);
    println!("{:?} {:?} {}", inner, same, Rc::strong_count(&boxed_rc));
    let r = &mut n;
    let last: Big = mem::take(&mut r.left);
    println!("{:?} {:?}", last, n.left);
    // Through references: `Self` is the referent, not the reference.
    let big = Big(10, 11, 12);
    let br = &big;
    let copied: Big = Clone::clone(&br);
    let s = String::from("text");
    let sr = &s;
    let t: String = Clone::clone(&sr);
    let k: i32 = Clone::clone(&&5);
    println!("{:?} {} {}", copied, t, k);
}
