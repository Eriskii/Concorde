//@ aux-crate: libc=macs.rs
//@ editions: 2015 2024
// Paths: explicit dep+root alias beat sysroot; other extern sources keep original dep, macros defining crate.
extern crate libc as alloc;
extern crate self as libc;
extern crate alloc as heap;

#[macro_export]
macro_rules! secret {
    ($n:expr) => { $n + 100 };
}

pub trait Storage<T> {
    type Block;
}
impl Storage<u32> for () {
    type Block = u64;
}
mod nested {
    pub struct Table<T: libc::Storage<u32>>(pub T::Block);
    pub fn bytes() -> heap::vec::Vec<u8> {
        extern crate alloc as local;
        let bytes: local::vec::Vec<u8> = vec![1, 2];
        bytes
    }
}
fn main() {
    let table = nested::Table::<()>(alloc::twice(21) as u64);
    println!("{} {} {:?}", table.0, alloc::secret!(4), nested::bytes());
    {
        extern crate self as alloc;
        println!("{} {}", alloc::secret!(4), ::alloc::secret!(4));
    }
}
