// Async drop of a box's allocator (lower7): a `Box<T, A>` whose `A` needs async drop is async-dropped in an `async`
// body, its allocator awaited after the allocation is freed, also when its contents were moved out; in sync code the
// allocator is dropped synchronously.
//@ edition: 2021
#![feature(async_drop, allocator_api)]
#![allow(incomplete_features)]

use std::alloc::{AllocError, Allocator, Global, Layout};
use std::future::{AsyncDrop, Future};
use std::pin::{Pin, pin};
use std::ptr::NonNull;
use std::task::{Context, Poll, Waker};

struct Alloc(usize);

impl Drop for Alloc {
    fn drop(&mut self) {
        println!("Alloc::drop({})", self.0);
    }
}

impl AsyncDrop for Alloc {
    async fn drop(self: Pin<&mut Self>) {
        println!("Alloc::async drop({})", self.0);
    }
}

unsafe impl Allocator for Alloc {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        Global.allocate(layout)
    }
    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        unsafe { Global.deallocate(ptr, layout) }
    }
}

struct Item(usize);

impl Drop for Item {
    fn drop(&mut self) {
        println!("Item::drop({})", self.0);
    }
}

async fn whole(base: usize) {
    let _b = Box::new_in(Item(base), Alloc(base + 1));
    println!("whole body");
}

async fn moved_contents(base: usize, take: bool) {
    let b = Box::new_in(Item(base), Alloc(base + 1));
    if take {
        let x = *b;
        println!("took {}", x.0);
    } else {
        let y = b;
        println!("moved box {}", y.0);
    }
    println!("end of moved_contents");
}

fn block_on<F: Future>(f: F) -> F::Output {
    let mut f = pin!(f);
    let mut cx = Context::from_waker(Waker::noop());
    loop {
        if let Poll::Ready(v) = f.as_mut().poll(&mut cx) {
            return v;
        }
    }
}

fn main() {
    {
        let b = Box::new_in(Item(1), Alloc(2));
        let x = *b;
        println!("sync took {}", x.0);
    }
    block_on(whole(10));
    block_on(moved_contents(20, true));
    block_on(moved_contents(30, false));
    println!("done");
}
