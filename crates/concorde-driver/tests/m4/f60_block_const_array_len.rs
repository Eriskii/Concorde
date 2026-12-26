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

// Same function; each signature sees own block items.
const fn bytes<const N: usize>() -> [u8; N] {
    [0; N]
}

fn siblings() -> (usize, usize) {
    let a = {
        const N: usize = 1;
        const BUFFER: [u8; N] = bytes();
        BUFFER.len()
    };
    let b = {
        const BUFFER: [u8; N] = bytes();
        const N: usize = 2;
        BUFFER.len()
    };
    (a, b)
}

const WIDTH: usize = 17;

fn shadowed() -> (usize, usize, usize) {
    const fn width() -> usize {
        2
    }
    const WIDTH: usize = 5;
    let inner = {
        const WIDTH: usize = width();
        const B: [u8; WIDTH + 1] = bytes();
        B.len()
    };
    const OUTER: [u8; WIDTH] = bytes();
    fn generic<const WIDTH: usize>() -> [u8; WIDTH] {
        [0; WIDTH]
    }
    (inner, OUTER.len(), generic::<7>().len())
}

const SHORT: usize = 2;

fn imported() -> (usize, usize) {
    use crate::SHORT as WIDTH;
    const LOCAL: [u8; WIDTH] = bytes();
    mod child {
        use crate::WIDTH;
        pub const BUFFER: [u8; WIDTH] = crate::bytes();
    }
    (LOCAL.len(), child::BUFFER.len())
}

fn main() {
    lock(5).fetch_add(2, Ordering::Relaxed);
    lock(72).fetch_add(3, Ordering::Relaxed);
    println!("{} {}", lock(5).load(Ordering::Relaxed), lock(6).load(Ordering::Relaxed));
    println!("{:?}", table());
    assert_eq!(siblings(), (1, 2));
    assert_eq!(shadowed(), (3, 5, 7));
    assert_eq!(imported(), (2, 17));
}
