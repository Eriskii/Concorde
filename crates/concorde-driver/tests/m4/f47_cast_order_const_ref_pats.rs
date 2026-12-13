// Casts coerce after the fallback and inner casts first (rustc's deferred cast checks): in `&mut p as *mut _ as *mut _`
// passed as a `*mut Byte`, the outer cast's target is `Byte` and the inner's the type of `p`; the two casts' variables
// were unified, so `p` became a `Byte` ("method not found: .read on u8"). And a pattern path to an associated const of a
// reference type (`i32::CONST_REF`) matches the reference itself: the matched `&[u8; 3]` was peeled first, so it never
// matched.
use std::mem::{self, MaybeUninit};
use std::ptr;

type Byte = MaybeUninit<u8>;

const unsafe fn memcpy(dst: *mut Byte, src: *const Byte, n: usize) {
    let mut i = 0;
    while i < n {
        unsafe { *dst.add(i) = *src.add(i) };
        i += 1;
    }
}

const MEMCPY_RET: MaybeUninit<*const i32> = unsafe {
    let ptr = &42;
    let mut ptr2 = MaybeUninit::new(ptr::null::<i32>());
    memcpy(&mut ptr2 as *mut _ as *mut _, &ptr as *const _ as *const _, mem::size_of::<&i32>());
    ptr2
};

fn load_u32(buf: &[u8]) -> u32 {
    let mut data = 0u32;
    unsafe { ptr::copy_nonoverlapping(buf.as_ptr(), &mut data as *mut _ as *mut u8, 4) };
    data.to_le()
}

const CONST_REF: &[u8; 3] = b"foo";

trait Foo {
    const CONST_REF_DEFAULT: &'static [u8; 3] = b"bar";
    const CONST_REF: &'static [u8; 3];
}

impl Foo for i32 {
    const CONST_REF: &'static [u8; 3] = b"jjj";
}

impl Foo for i64 {
    const CONST_REF_DEFAULT: &'static [u8; 3] = b"ggg";
    const CONST_REF: &'static [u8; 3] = b"fff";
}

struct S;

impl S {
    const NAME: &'static str = "s";
}

fn which(t: (&[u8; 3], &[u8; 3])) -> u32 {
    match t {
        (i32::CONST_REF_DEFAULT, i32::CONST_REF) => 1,
        (i64::CONST_REF_DEFAULT, i64::CONST_REF) => 2,
        (CONST_REF, _) => 3,
        _ => 0,
    }
}

fn main() {
    let ptr = &7;
    let mut ptr2 = MaybeUninit::new(ptr::null::<i32>());
    unsafe { memcpy(&mut ptr2 as *mut _ as *mut _, &ptr as *const _ as *const _, mem::size_of::<&i32>()) };
    println!("{}", unsafe { ptr2.assume_init().read() });
    println!("{}", unsafe { MEMCPY_RET.assume_init().read() });
    println!("{:#x}", load_u32(&[1, 2, 3, 4, 5]));
    println!("{} {} {} {}", which((b"bar", b"jjj")), which((b"ggg", b"fff")), which((b"foo", b"xxx")), which((b"a!a", b"bbb")));
    match "s" {
        S::NAME => println!("name"),
        _ => println!("other"),
    }
}
