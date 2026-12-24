// Extern statics with a `#[linkage]`: each is a pointer to its symbol, null when an `extern_weak` one is missing (std's
// `weak!` on Linux; every std program crashed there before `main` when the static was read at the symbol itself).
// macOS's linker wants every symbol to exist, so the missing ones are Linux's only.
#![feature(linkage)]
#![allow(non_upper_case_globals)]
use std::ffi::{c_char, c_int, c_void};

type Parse = unsafe extern "C" fn(*const c_char) -> c_int;
type Missing = unsafe extern "C" fn() -> c_int;

unsafe extern "C" {
    #[linkage = "extern_weak"]
    static atoi: Option<Parse>;
    #[linkage = "external"]
    #[link_name = "getppid"]
    static PARENT: *const c_void;
    fn getppid() -> c_int;
}
#[cfg(target_os = "linux")]
unsafe extern "C" {
    #[linkage = "extern_weak"]
    static concorde_no_such_function: Option<Missing>;
    #[linkage = "extern_weak"]
    static concorde_no_such_data: *const c_void;
}
#[cfg(not(target_os = "linux"))]
static concorde_no_such_function: Option<Missing> = None;
#[cfg(not(target_os = "linux"))]
static mut concorde_no_such_data: *const c_void = std::ptr::null();

#[inline(never)]
fn missing() -> &'static Option<Missing> {
    unsafe { &concorde_no_such_function }
}

#[inline(never)]
fn there() -> &'static Option<Parse> {
    unsafe { &atoi }
}

struct Say;
impl Drop for Say {
    fn drop(&mut self) {
        println!("thread-local dropped");
    }
}
thread_local!(static LOCAL: Say = const { Say });

fn main() {
    let f = unsafe { atoi }.expect("atoi");
    println!("{}", unsafe { f(c"42".as_ptr()) });
    let parent: unsafe extern "C" fn() -> c_int = unsafe { std::mem::transmute(PARENT) };
    println!("{}", unsafe { parent() == getppid() });
    println!("{} {}", missing().is_none(), unsafe { concorde_no_such_data }.is_null());
    println!("{} {}", std::ptr::eq(there(), there()), there().is_some_and(|g| unsafe { g(c"7".as_ptr()) } == 7));
    // (Its destructor is registered through `__cxa_thread_atexit_impl` on Linux, an extern_weak static.)
    std::thread::spawn(|| LOCAL.with(|_| ())).join().unwrap();
}
