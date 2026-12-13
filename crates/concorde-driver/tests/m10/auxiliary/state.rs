//@ edition: 2021
// State in a library: a static with interior mutability, a `thread_local!`, a `static mut` behind a function, a
// generic struct with a blanket trait impl, an associated const, and a trait with an associated type.
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

pub static CALLS: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    pub static DEPTH: Cell<u32> = const { Cell::new(0) };
}

pub fn bump() -> usize {
    CALLS.fetch_add(1, Ordering::SeqCst) + 1
}

pub fn enter() -> u32 {
    DEPTH.with(|d| {
        d.set(d.get() + 1);
        d.get()
    })
}

pub trait Named {
    const KIND: &'static str;
    fn name(&self) -> String;
}

pub struct Wrapper<T>(pub T);

impl<T: std::fmt::Debug> Named for Wrapper<T> {
    const KIND: &'static str = "wrapper";
    fn name(&self) -> String {
        format!("Wrapper({:?})", self.0)
    }
}

pub trait Container {
    type Item;
    fn first(&self) -> Option<&Self::Item>;
}

impl<T> Container for Vec<T> {
    type Item = T;
    fn first(&self) -> Option<&T> {
        self.get(0)
    }
}

pub fn describe<N: Named>(n: &N) -> String {
    format!("{}: {}", N::KIND, n.name())
}
