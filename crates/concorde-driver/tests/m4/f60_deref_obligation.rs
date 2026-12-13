// An overloaded `*x` on a type with unknowns keeps `T: Deref` as an obligation (rustc's), so the impl's where-clauses
// decide them once known: once_cell's `Lazy<T, F = fn() -> T>` built by `Lazy::new(|| 6 * 7)` (the default is not
// used in an expression path) derefs through `impl<T, F: FnOnce() -> T> Deref`, which makes the closure's output `T`.
use std::cell::Cell;
use std::ops::Deref;

struct Lazy<T, F = fn() -> T> {
    cell: Cell<Option<T>>,
    init: Cell<Option<F>>,
}

impl<T, F> Lazy<T, F> {
    const fn new(f: F) -> Lazy<T, F> {
        Lazy { cell: Cell::new(None), init: Cell::new(Some(f)) }
    }
}

impl<T: Copy, F: FnOnce() -> T> Deref for Lazy<T, F> {
    type Target = T;
    fn deref(&self) -> &T {
        if let Some(f) = self.init.take() {
            println!("init");
            self.cell.set(Some(f()));
        }
        unsafe { &*(self.cell.as_ptr() as *const Option<T>) }.as_ref().unwrap()
    }
}

fn main() {
    let local = Lazy::new(|| 6 * 7);
    println!("{}", *local);
    println!("{}", *local + 1);
    let pair = Lazy::new(|| (1u8, 'x'));
    let (a, b) = *pair;
    println!("{a} {b}");
    // The default: a closure coerced to `fn() -> u64`.
    let g: Lazy<u64> = Lazy::new(|| 5);
    println!("{}", *g * 2);
}
