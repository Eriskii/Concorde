#![no_std]
#![no_main]

#[no_mangle]
pub extern "C" fn rust_eh_personality() {}

extern "C" {
    fn write(fd: i32, buf: *const u8, n: usize) -> isize;
}

#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    loop {}
}

fn out(s: &[u8]) {
    unsafe {
        write(1, s.as_ptr(), s.len());
    }
}

fn out_u64(mut n: u64) {
    let mut buf = [0u8; 24];
    let mut i = 24usize;
    if n == 0 {
        i -= 1;
        buf[i] = b'0';
    }
    while n > 0 {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
    }
    unsafe {
        write(1, &buf[i] as *const u8, 24 - i);
    }
}

fn line(label: &[u8], v: u64) {
    out(label);
    out(b" = ");
    out_u64(v);
    out(b"\n");
}

// Two traits with a method of one name: a `use` in a block brings its trait into scope in that block only.
mod a {
    pub trait A {
        fn m(&self) -> u64 {
            1
        }
        const VAL: u64;
    }
    impl A for u8 {
        const VAL: u64 = 300;
    }
}
mod b {
    pub trait B {
        fn m(&self) -> u64 {
            20
        }
    }
    impl B for u8 {}
}
mod g {
    pub mod inner {
        pub trait G {
            fn twice(&self) -> u64;
        }
        impl G for u64 {
            fn twice(&self) -> u64 {
                *self * 2
            }
        }
    }
}

fn blocks() -> u64 {
    let x = {
        use a::A;
        7u8.m()
    };
    let y = {
        use b::B;
        7u8.m()
    };
    x + y
}

fn sequential() -> u64 {
    {
        use a::A;
        let _ = 3u8.m();
    }
    {
        use b::B;
        3u8.m()
    }
}

fn nested_item() -> u64 {
    use b::B;
    // Items of a block see its `use`s.
    fn inner() -> u64 {
        5u8.m()
    }
    inner()
}

fn globbed() -> u64 {
    let v = {
        use g::inner::*;
        21u64.twice()
    };
    v
}

// A block `use` in a const or static initializer: the trait's associated const by a type-relative path.
const K: u64 = {
    use a::A;
    u8::VAL
};
static S: u64 = {
    use a::A;
    u8::VAL + 1
};

#[no_mangle]
pub extern "C" fn main(_a: i32, _b: *const *const u8) -> i32 {
    line(b"blocks", blocks());
    line(b"sequential", sequential());
    line(b"nested item", nested_item());
    line(b"globbed", globbed());
    line(b"const", K);
    line(b"static", S);
    0
}
