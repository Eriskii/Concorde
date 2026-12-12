#![feature(coroutines, coroutine_trait, stmt_expr_attributes)]
use std::ops::Coroutine;
use std::pin::Pin;
struct D(&'static str);
impl Drop for D { fn drop(&mut self) { println!("drop {}", self.0); } }
fn mk() -> impl Coroutine<Yield = (), Return = ()> {
    let a = D("a"); let b = D("b");
    #[coroutine] move || { let l = D("local"); let _ = (&a, &b); yield; let _ = &l; }
}
fn main() {
    println!("unresumed"); drop(mk());
    println!("suspended"); let mut g = mk(); let _ = Pin::new(&mut g).resume(()); drop(g);
    println!("done"); let mut g = mk(); let _ = Pin::new(&mut g).resume(()); let _ = Pin::new(&mut g).resume(()); println!("dropping"); drop(g);
}
