// A static declared in a fn whose array length names a const declared beside it (crossbeam-utils'
// `atomic_cell::lock`: `const LEN: usize = 67; static LOCKS: [CachePadded<SeqLock>; LEN] = [L; LEN];`): the length is
// an anonymous const of the static's signature, resolved in the module before; the fn's own items are looked at now.
use std::sync::atomic::{AtomicUsize, Ordering};

fn lock(addr: usize) -> &'static AtomicUsize {
    const LEN: usize = 67;
    #[allow(clippy::declare_interior_mutable_const)]
    const L: AtomicUsize = AtomicUsize::new(0);
    static LOCKS: [AtomicUsize; LEN] = [L; LEN];
    &LOCKS[addr % LEN]
}

fn table() -> &'static [u8] {
    const N: usize = 3;
    {
        const M: usize = N + 1;
        static T: [u8; M] = [1, 2, 3, 4];
        &T
    }
}

fn main() {
    lock(5).fetch_add(2, Ordering::Relaxed);
    lock(72).fetch_add(3, Ordering::Relaxed);
    println!("{} {}", lock(5).load(Ordering::Relaxed), lock(6).load(Ordering::Relaxed));
    println!("{:?}", table());
}
