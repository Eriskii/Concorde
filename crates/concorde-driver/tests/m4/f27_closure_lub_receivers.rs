// `if` / `match` arms that are closures without upvars coerce to a fn pointer (TYPES.md rule 86: std's
// `thread_local!` const initializers, here a user's own), a safe fn pointer to an unsafe one, and method receivers
// past the deref chain with `arbitrary_self_types` (rule 87: `Receiver` targets, raw pointer pointees, `*mut T` as
// `*const T`).
#![feature(arbitrary_self_types, arbitrary_self_types_pointers)]
use std::cell::{Cell, RefCell};
use std::rc::Rc;

thread_local! {
    static COUNT: Cell<(usize, bool)> = const { Cell::new((0, false)) };
    static NAMES: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

fn pick(c: bool) -> fn(i32) -> i32 {
    if c { |x| x + 1 } else { |x| x * 10 }
}

fn table(k: u8) -> fn(&str) -> usize {
    match k {
        0 => |s| s.len(),
        1 => |s| s.chars().filter(|c| c.is_uppercase()).count(),
        _ => str::len,
    }
}

unsafe fn call_unsafe(f: unsafe fn(u32) -> u32, x: u32) -> u32 {
    unsafe { f(x) }
}

struct SmartPtr<T>(T);

impl<T> std::ops::Receiver for SmartPtr<T> {
    type Target = T;
}

struct Foo {
    x: i32,
}

impl Foo {
    fn by_smart(self: SmartPtr<Self>) -> i32 {
        self.0.x * 2
    }
    fn by_ref_smart(self: &SmartPtr<Self>) -> i32 {
        self.0.x + 100
    }
    fn by_ptr(self: *const Self) -> i32 {
        unsafe { (*self).x }
    }
    fn by_rc_ptr(self: Rc<*const Self>) -> i32 {
        unsafe { (**self).x - 1 }
    }
}

fn main() {
    COUNT.with(|c| c.set((c.get().0 + 2, true)));
    COUNT.set((COUNT.get().0 + 1, COUNT.get().1));
    NAMES.with_borrow_mut(|v| v.push("a".to_string()));
    NAMES.with_borrow_mut(|v| v.push("b".to_string()));
    println!("{:?} {:?}", COUNT.get(), NAMES.with_borrow(|v| v.join(",")));
    std::thread::spawn(|| println!("other thread {:?}", COUNT.get())).join().unwrap();

    println!("{} {}", pick(true)(5), pick(false)(5));
    println!("{} {} {}", table(0)("HeLLo"), table(1)("HeLLo"), table(2)("HeLLo"));
    let g = if COUNT.get().1 { |x: u32| x << 1 } else { |x: u32| x };
    println!("{}", unsafe { call_unsafe(g, 21) });

    let p = SmartPtr(Foo { x: 7 });
    println!("{}", p.by_ref_smart());
    println!("{}", p.by_smart());
    let f = Foo { x: 42 };
    let raw: *const Foo = &f;
    println!("{}", raw.by_ptr());
    let mut m = Foo { x: 9 };
    let rawm: *mut Foo = &mut m;
    println!("{}", rawm.by_ptr());
    println!("{}", Rc::new(raw).by_rc_ptr());
}
