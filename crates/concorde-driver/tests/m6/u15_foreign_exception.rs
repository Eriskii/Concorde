// A foreign exception (raised with a non-Rust class through `_Unwind_RaiseException`, a `C-unwind` import) unwinds
// through Rust frames, running their drops, and `catch_unwind` aborts on it ("Rust cannot catch foreign exceptions").
use std::panic;
struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}
#[repr(C)]
struct Exc {
    class: u64,
    cleanup: Option<extern "C" fn(u32, *mut Exc)>,
    private: [usize; 2],
}
unsafe extern "C-unwind" {
    fn _Unwind_RaiseException(e: *mut Exc) -> u32;
}
extern "C" fn cleanup(_r: u32, _e: *mut Exc) {}
fn raise() {
    let _r = D("raiser local");
    let e = Box::into_raw(Box::new(Exc {
        class: u64::from_ne_bytes(*b"CLNGC++\0"),
        cleanup: Some(cleanup),
        private: [0; 2],
    }));
    let code = unsafe { _Unwind_RaiseException(e) };
    println!("raise returned {}", code);
}
fn main() {
    let _m = D("main");
    println!("start");
    let r = panic::catch_unwind(|| {
        let _c = D("closure local");
        raise();
    });
    println!("caught {}", r.is_err());
}
