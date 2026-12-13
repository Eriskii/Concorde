use std::ffi::CStr;

fn main() {
    unsafe {
        let s = b"hello libc\0";
        println!("{}", libc::strlen(s.as_ptr() as *const libc::c_char));
        println!("{} {}", libc::abs(-42), libc::atoi(b"1234xyz\0".as_ptr() as *const libc::c_char));
        let mut buf = [0u8; 32];
        let n = libc::snprintf(buf.as_mut_ptr() as *mut libc::c_char, buf.len(), b"%d-%s\0".as_ptr() as *const libc::c_char, 7 as libc::c_int, b"x\0".as_ptr());
        println!("{} {:?}", n, CStr::from_ptr(buf.as_ptr() as *const libc::c_char));
        let p = libc::malloc(64) as *mut u8;
        libc::memset(p as *mut libc::c_void, 0xab, 64);
        println!("{:x} {:x}", *p, *p.add(63));
        libc::free(p as *mut libc::c_void);
        println!("{} {} {}", libc::EINVAL, libc::O_RDONLY, std::mem::size_of::<libc::stat>());
        let home = libc::getenv(b"CONCORDE_CORPUS_UNSET\0".as_ptr() as *const libc::c_char);
        println!("{}", home.is_null());
    }
}
