//@ editions: 2021
// `Box<dyn Trait>`, `Vec` and other collections, arrays and slices: element drop order.
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::rc::Rc;
struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}
trait T {
    fn name(&self) -> &'static str;
}
impl T for D {
    fn name(&self) -> &'static str {
        self.0
    }
}
struct W(D, D);
impl T for W {
    fn name(&self) -> &'static str {
        "w"
    }
}

fn main() {
    println!("box dyn");
    {
        let b: Box<dyn T> = Box::new(D("boxed"));
        let w: Box<dyn T> = Box::new(W(D("w0"), D("w1")));
        println!("{} {}", b.name(), w.name());
    }
    println!("vec of boxes");
    {
        let v: Vec<Box<dyn T>> = vec![Box::new(D("v0")), Box::new(W(D("vw0"), D("vw1"))), Box::new(D("v2"))];
        println!("len {}", v.len());
    }
    println!("vec ops");
    {
        let mut v = vec![D("e0"), D("e1"), D("e2"), D("e3"), D("e4")];
        v.pop();
        println!("popped");
        v.remove(1);
        println!("removed");
        v.truncate(2);
        println!("truncated");
        v.insert(0, D("e5"));
        v[1] = D("e6");
        println!("assigned");
        v.clear();
        println!("cleared");
        v.push(D("e7"));
    }
    println!("vecdeque");
    {
        let mut q = VecDeque::new();
        q.push_back(D("q0"));
        q.push_back(D("q1"));
        q.push_front(D("q2"));
    }
    println!("btreemap");
    {
        let mut m = BTreeMap::new();
        m.insert(3, D("m3"));
        m.insert(1, D("m1"));
        m.insert(2, D("m2"));
        m.insert(1, D("m1 again"));
        println!("inserted");
    }
    println!("hashmap one");
    {
        let mut h = HashMap::new();
        h.insert("k", D("h0"));
        h.insert("k", D("h1"));
        println!("replaced");
    }
    println!("array");
    {
        let a = [D("a0"), D("a1"), D("a2")];
        println!("len {}", a.len());
    }
    println!("boxed slice");
    {
        let s: Box<[D]> = vec![D("s0"), D("s1")].into_boxed_slice();
        println!("len {}", s.len());
    }
    println!("rc");
    {
        let r = Rc::new(D("rc"));
        let r2 = r.clone();
        drop(r);
        println!("one left");
        drop(r2);
    }
    println!("nested vec");
    {
        let _v = vec![vec![D("n00"), D("n01")], vec![D("n10")]];
    }
    println!("option and result");
    {
        let _o = Some(D("some"));
        let _r: Result<D, D> = Err(D("err"));
    }
    println!("end");
}
