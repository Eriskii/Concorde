// A call's callee is autodereferenced through overloaded `Deref` as well as references and boxes (rustc's callee
// autoderef): `Arc<Box<closure>>`, `Rc<closure>`, `Arc<dyn Fn>` called directly (tests/ui
// autoderef-arc-boxed-closure-call: "call of a struct without a callee").
use std::rc::Rc;
use std::sync::Arc;

fn main() {
    let x = 5;
    let command = Arc::new(Box::new(|| x * 2));
    println!("{}", command());
    let add = Rc::new(|a: i32, b: i32| a + b);
    println!("{}", add(3, 4));
    let dynf: Arc<dyn Fn(&str) -> usize> = Arc::new(|s: &str| s.len());
    println!("{}", dynf("four"));
    let nested = Rc::new(Arc::new(move |s: String| s + "!"));
    println!("{}", nested(String::from("hi")));
}
