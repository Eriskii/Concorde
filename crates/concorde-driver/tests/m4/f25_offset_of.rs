// `offset_of!` (`builtin # offset_of(..)`, LOWER.md): named, nested and tuple fields of user structs, a field order
// the layout changes, and std's `SUN_PATH_OFFSET` (`offset_of!(libc::sockaddr_un, sun_path)`) behind every Unix
// socket address.
use std::io::{Read, Write};
use std::mem::offset_of;
use std::os::unix::net::{SocketAddr, UnixListener, UnixStream};

#[repr(C)]
struct Inner {
    a: u8,
    b: u32,
}
#[repr(C)]
struct Outer {
    x: u16,
    inner: Inner,
    t: (u8, u64),
}
#[allow(dead_code)]
struct Tup(u8, u64);
#[allow(dead_code)]
struct Plain {
    small: u8,
    big: u64,
}

fn main() {
    println!("{} {} {}", offset_of!(Outer, x), offset_of!(Outer, inner), offset_of!(Outer, inner.b));
    println!("{} {} {}", offset_of!(Outer, t.1), offset_of!(Tup, 1), offset_of!(Plain, small));
    let a = SocketAddr::from_pathname("/tmp/concorde-f25.sock").unwrap();
    println!("{:?} {}", a.as_pathname(), a.is_unnamed());

    let path = std::env::temp_dir().join(format!("concorde-f25-{}.sock", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let listener = UnixListener::bind(&path).unwrap();
    println!("bound {}", listener.local_addr().unwrap().as_pathname() == Some(path.as_path()));
    let mut client = UnixStream::connect(&path).unwrap();
    let (mut server, _) = listener.accept().unwrap();
    client.write_all(b"ping").unwrap();
    let mut buf = [0u8; 4];
    server.read_exact(&mut buf).unwrap();
    println!("{}", std::str::from_utf8(&buf).unwrap());
    std::fs::remove_file(&path).unwrap();
}
