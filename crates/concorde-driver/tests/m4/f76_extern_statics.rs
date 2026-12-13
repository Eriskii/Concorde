// Extern statics (lower7): a library's data symbol is the address dyld binds (`__stdoutp`, `mach_task_self_` of
// libSystem); one the program defines (`#[no_mangle]`) is that static, also through a `static` that points at it; a
// `#[used]` constructor in `__DATA,__mod_init_func` runs before `main`.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};

unsafe extern "C" {
    static __stdoutp: *mut c_void;
    static mach_task_self_: u32;
    #[link_name = "COUNT"]
    static mut COUNT_IMPORT: u32;
    #[link_name = "SHARED_NAME"]
    static RENAMED: u64;
}

#[unsafe(no_mangle)]
static mut COUNT: u32 = 7;

#[unsafe(export_name = "SHARED_NAME")]
static SHARED: u64 = 99;

static POINTS_AT_COUNT: &u32 = unsafe { &*&raw const COUNT_IMPORT };

static CTOR_RAN: AtomicU32 = AtomicU32::new(0);

#[used]
#[unsafe(link_section = "__DATA,__mod_init_func,mod_init_funcs")]
static CONSTRUCTOR: extern "C" fn() = constructor;

extern "C" fn constructor() {
    CTOR_RAN.fetch_add(1, Ordering::SeqCst);
}

fn main() {
    println!("constructor ran {} time(s)", CTOR_RAN.load(Ordering::SeqCst));
    unsafe {
        println!("stdout file is set: {}", !__stdoutp.is_null());
        println!("task port is set: {}", mach_task_self_ != 0);
        COUNT_IMPORT += 1;
        println!("{} {} {}", COUNT_IMPORT, *POINTS_AT_COUNT, RENAMED + SHARED);
        let p = &raw const COUNT;
        println!("{}", std::ptr::eq(p, POINTS_AT_COUNT));
    }
}
