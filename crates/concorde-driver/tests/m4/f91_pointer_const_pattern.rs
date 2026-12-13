// A raw pointer constant as a pattern (getrandom's `match self.addr.load(..) { Self::UNINIT => .., addr => .. }` with
// `const UNINIT: *mut c_void = 1 as *mut c_void`): the comparison is of the pointer's word; lowering asked the back end
// for a compare-and-jump of pointers, which it has no code for ("no stencil for op code 71 type 7").
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicPtr, Ordering};
struct Weak {
    addr: AtomicPtr<c_void>,
}
impl Weak {
    const UNINIT: *mut c_void = 1 as *mut c_void;
    fn ptr(&self, v: usize) -> Option<NonNull<c_void>> {
        match self.addr.load(Ordering::Relaxed) {
            Self::UNINIT => {
                let addr = v as *mut c_void;
                self.addr.store(addr, Ordering::Release);
                NonNull::new(addr)
            }
            addr => NonNull::new(addr),
        }
    }
}
const P: *const u8 = 8 as *const u8;
fn main() {
    let w = Weak { addr: AtomicPtr::new(Weak::UNINIT) };
    println!("{:?}", w.ptr(0x40).map(|p| p.as_ptr() as usize));
    println!("{:?}", w.ptr(0x80).map(|p| p.as_ptr() as usize));
    let w = Weak { addr: AtomicPtr::new(Weak::UNINIT) };
    println!("{:?}", w.ptr(0).map(|p| p.as_ptr() as usize));
    println!("{:?}", w.ptr(0x10).map(|p| p.as_ptr() as usize));
    for x in [8usize, 9] {
        match x as *const u8 {
            P => println!("eight"),
            _ => println!("other"),
        }
    }
}
