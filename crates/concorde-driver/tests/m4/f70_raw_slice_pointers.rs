// References to raw slice and `str` pointers, by coercion and by `as`: `&[T; N]`, `&mut [T; N]`, `&str`, a box's
// contents and reborrows of raw pointers (`&*p`, `&mut *p`) to `*const [T]`, `*mut [T]` and `*const str` keep the
// length. The checker unified a reborrow's pointee with the raw slice's (`&*p` of a `*const [u8; 2]` became a
// `&[u8]`) before the source was known, and the lowering had no length to give it: a garbage length, a silent
// miscompile (tests/ui `cast/cast-rfc0401.rs`).
fn len_c(p: *const [u8]) -> usize {
    p.len()
}

fn len_m(p: *mut [u16]) -> usize {
    p.len()
}

fn len_s(p: *const str) -> usize {
    unsafe { (&*p).len() }
}

unsafe fn reborrows(p: *const [u8; 2], q: *mut [u16; 3], r: &[u8; 2]) -> [usize; 5] {
    unsafe {
        let a: *const [u8] = &*p;
        let b: *mut [u16] = &mut *q;
        let c: *const [u16] = &mut *q;
        let d: *const [u8] = &*r;
        let e = &*p as *const [u8];
        [a.len(), b.len(), c.len(), d.len(), e.len()]
    }
}

fn arr() -> [u8; 3] {
    [1, 2, 3]
}

fn generic<T: Copy>(x: &[T; 4]) -> (usize, usize) {
    let p: *const [T] = x;
    let q = x as *const [T];
    (p.len(), q.len())
}

fn main() {
    let l = [1u8, 2, 3];
    let mut m = [1u16, 2, 3, 4];
    let s = "hello";
    let mut b: Box<[u8]> = vec![9, 8, 7, 6, 5].into_boxed_slice();

    let a1: *const [u8] = &l;
    let a2: *mut [u16] = &mut m;
    let a3: *const [u16] = &mut m;
    let a4: *const str = s;
    let a5: *const [u8] = &*b;
    let a6: *mut [u8] = &mut *b;
    let a7: *const [u8] = &b[..];
    let a8: *const [i32] = &[4, 5, 6, 7, 8, 9];
    let a9: *const [u8] = &arr();
    let a10: *const [u8] = unsafe { &*a9 };
    println!("coerced {} {} {} {} {} {} {} {} {} {}", a1.len(), a2.len(), a3.len(), len_s(a4), a5.len(), a6.len(),
        a7.len(), a8.len(), a9.len(), a10.len());
    println!("arguments {} {} {}", len_c(&l), len_m(&mut m), len_s(s));

    let c1 = &l as *const [u8];
    let c2 = &mut m as *mut [u16];
    let c3 = &mut m as *const [u16];
    let c4 = s as *const str;
    let c5 = &*b as *const [u8];
    let c6 = &mut *b as *mut [u8];
    let c7 = &l as *const [u8; 3] as *const [u8];
    println!("cast {} {} {} {} {} {} {}", c1.len(), c2.len(), c3.len(), len_s(c4), c5.len(), c6.len(), c7.len());
    println!("{:?} {:?}", unsafe { &*c1 }, unsafe { &*c6 });

    let x = &l as *const _ as usize;
    let y = &l as *const [u8] as *const u8 as usize;
    println!("addresses {}", x == y);

    let mut q = [7u16; 3];
    println!("reborrows {:?}", unsafe { reborrows(&[1, 2], &mut q, &[3, 4]) });
    println!("generic {:?} {:?}", generic(&[1u64; 4]), generic(&['a'; 4]));

    let w: *mut [u8; 2] = &mut [5u8, 6] as *mut [u8; 2];
    let w: *mut [u8] = unsafe { &mut *w };
    let ws = w as *mut str;
    println!("str view {}", len_s(ws));

    let r = Box::into_raw(b);
    println!("into_raw {}", r.len());
    unsafe { drop(Box::from_raw(r)) };
}
