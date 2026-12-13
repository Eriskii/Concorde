// `<S as Pointee>::Metadata` of a struct whose last field is unsized by itself (`dyn Tr`, `[u16]`, `str`) is the
// tail's (it was `()`: `ptr::from_raw_parts` made a thin pointer); a `#[thread_local]` static whose value holds
// pointers starts every thread from a template with relocations; generic signature consts nested through inference
// (`[A; N]` of a trait method, collected twice) build.
#![feature(ptr_metadata, thread_local)]

use std::cell::Cell;
use std::mem::MaybeUninit;
use std::ptr::{self, Pointee};

trait Tr {
    fn foo(&self) -> usize;
}

struct St {
    f: usize,
}

impl Tr for St {
    fn foo(&self) -> usize {
        self.f
    }
}

struct Qux<'a> {
    f: dyn Tr + 'a,
}

struct Bar {
    a: u8,
    f: [u16],
}

#[thread_local]
static A: &u8 = &42;

#[thread_local]
static S: Cell<&str> = Cell::new("hello");

const N: usize = 2;

trait CollectArray<A>: Iterator<Item = A> {
    fn inner_array(&mut self) -> [A; N];
    fn collect_array(&mut self) -> [A; N] {
        let result = self.inner_array();
        assert!(self.next().is_none());
        result
    }
}

impl<A, I: ?Sized + Iterator<Item = A>> CollectArray<A> for I {
    fn inner_array(&mut self) -> [A; N] {
        let mut result: [MaybeUninit<A>; N] = [const { MaybeUninit::uninit() }; N];
        for (dest, item) in result.iter_mut().zip(self) {
            *dest = MaybeUninit::new(item);
        }
        unsafe { ptr::read(&result as *const [MaybeUninit<A>; N] as *const [A; N]) }
    }
}

fn main() {
    println!("{} {}", size_of::<<Qux as Pointee>::Metadata>(), size_of::<<Bar as Pointee>::Metadata>());
    let obj: &dyn Tr = &St { f: 42 };
    let data = St { f: 234 };
    let q: &Qux = unsafe { &*ptr::from_raw_parts::<Qux>(&data as *const St as *const (), ptr::metadata(obj)) };
    println!("{}", q.f.foo());
    let words = [7u16, 8, 9, 10];
    let b: &Bar = unsafe { &*ptr::from_raw_parts::<Bar>(words.as_ptr() as *const (), 3) };
    println!("{} {:?}", b.a, &b.f);

    println!("{} {}", *A, S.get());
    S.set("main");
    std::thread::spawn(|| println!("{} {}", *A, S.get())).join().unwrap();
    println!("{}", S.get());

    let m = [[1, 2], [3, 4]].iter().map(|row| row.iter().collect_array()).collect_array();
    println!("{m:?}");
}
