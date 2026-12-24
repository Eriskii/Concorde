//@ linux-lib: libz.so.1
// A native library besides libSystem: `#[link(name = "z")]` is `/usr/lib/libz.dylib` (here from the shared cache), which
// the executable loads (`LC_LOAD_DYLIB`) and its imports bind to (ordinal 2). On Linux it is the `libz.so` of a `-L`
// folder, which the executable asks for by the name in it (`libz.so.1`). Foreign fns the program defines itself
// (`#[no_mangle]`, `#[export_name]`) are called directly, as the linker binds them.
use std::ffi::{CStr, c_char, c_uint, c_ulong};

#[link(name = "z")]
unsafe extern "C" {
    fn crc32(crc: c_ulong, buf: *const u8, len: c_uint) -> c_ulong;
    fn adler32(adler: c_ulong, buf: *const u8, len: c_uint) -> c_ulong;
    fn zlibVersion() -> *const c_char;
}

mod exports {
    #[no_mangle]
    pub extern "C" fn concorde_f36_triple(x: i32) -> i32 {
        x * 3
    }

    #[export_name = "concorde_f36_renamed"]
    pub extern "C" fn add_one(x: u64) -> u64 {
        x + 1
    }
}

unsafe extern "C" {
    fn concorde_f36_triple(x: i32) -> i32;
    fn concorde_f36_renamed(x: u64) -> u64;
}

fn main() {
    let data = b"The quick brown fox jumps over the lazy dog";
    let (c, a) = unsafe { (crc32(0, data.as_ptr(), data.len() as c_uint), adler32(1, data.as_ptr(), data.len() as c_uint)) };
    println!("crc32 {c:08x} adler32 {a:08x}");
    let v = unsafe { CStr::from_ptr(zlibVersion()) };
    println!("zlib version starts with 1: {}", v.to_bytes().starts_with(b"1"));
    println!("{} {}", unsafe { concorde_f36_triple(14) }, unsafe { concorde_f36_renamed(41) });
}
