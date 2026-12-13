// A closure given as an argument has its body checked against the return type its `Fn*` bound gives (rustc deduces
// the closure's signature before its body): `OnceBox::get_or_init(|| Box::new(Box::new(src)))` with
// `F: FnOnce() -> Box<T>`, `T = Box<dyn RandomSource + Send + Sync>`, makes the inner box the object box. The body's
// calls fired first, the inner `Box::new` typed `Box<Default>`, and the body's coercion to `Box<Box<dyn ..>>` was taken
// for an unsizing lowering rejects (ahash's `get_src`, the cargo corpus's c62_ahash_dashmap).
use std::cell::OnceCell;

trait RandomSource {
    fn n(&self) -> u32;
}

struct DefaultRandomSource(u32);

impl RandomSource for DefaultRandomSource {
    fn n(&self) -> u32 {
        self.0
    }
}

impl Drop for DefaultRandomSource {
    fn drop(&mut self) {
        println!("drop source {}", self.0);
    }
}

struct OnceBox<T: ?Sized> {
    c: OnceCell<Box<T>>,
}

impl<T: ?Sized> OnceBox<T> {
    fn get_or_init<F: FnOnce() -> Box<T>>(&self, f: F) -> &T {
        self.c.get_or_init(f)
    }
}

fn get_src(rs: &OnceBox<Box<dyn RandomSource + Send + Sync>>) -> &dyn RandomSource {
    rs.get_or_init(|| {
        let src = DefaultRandomSource(42);
        Box::new(Box::new(src))
    })
    .as_ref()
}

fn apply<F: FnOnce() -> Option<Box<dyn RandomSource>>>(f: F) -> u32 {
    f().map_or(0, |s| s.n())
}

fn main() {
    let rs = OnceBox { c: OnceCell::new() };
    println!("{}", get_src(&rs).n());
    println!("{}", get_src(&rs).n());
    println!("{}", apply(|| Some(Box::new(DefaultRandomSource(7)))));
    let v: Vec<Box<dyn RandomSource>> = (1..3).map(|i| -> Box<dyn RandomSource> { Box::new(DefaultRandomSource(i)) }).collect();
    println!("{}", v.iter().map(|s| s.n()).sum::<u32>());
}
