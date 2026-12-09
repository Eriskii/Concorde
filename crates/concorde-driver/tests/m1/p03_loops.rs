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

fn out_i64(n: i64) {
    if n < 0 {
        out(b"-");
        out_u64((-(n + 1)) as u64 + 1);
    } else {
        out_u64(n as u64);
    }
}

fn nl() {
    out(b"\n");
}

fn line(label: &[u8], v: i64) {
    out(label);
    out(b" = ");
    out_i64(v);
    nl();
}

fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn is_prime(n: u32) -> bool {
    if n < 2 {
        return false;
    }
    let mut d = 2;
    while d * d <= n {
        if n % d == 0 {
            return false;
        }
        d += 1;
    }
    true
}

#[no_mangle]
pub extern "C" fn main(_argc: i32, _argv: *const *const u8) -> i32 {
    let mut sum = 0u64;
    let mut i = 1u64;
    while i <= 100 {
        sum += i;
        i += 1;
    }
    line(b"sum", sum as i64);
    let mut count = 0;
    let mut n = 0;
    loop {
        n += 1;
        if n > 200 {
            break;
        }
        if n % 2 == 0 {
            continue;
        }
        if is_prime(n) {
            count += 1;
        }
    }
    line(b"odd primes", count as i64);
    line(b"gcd", gcd(1071, 462) as i64);
    let mut fib = (0u64, 1u64);
    for _ in 0..50 {
        fib = (fib.1, fib.0 + fib.1);
    }
    line(b"fib50", fib.0 as i64);
    let mut total = 0;
    'outer: for a in 0..10 {
        for b in 0..10 {
            if a * b > 40 {
                break 'outer;
            }
            if b > a {
                continue 'outer;
            }
            total += a * b;
        }
    }
    line(b"nested", total as i64);
    let r = loop {
        total += 7;
        if total % 5 == 0 {
            break total;
        }
    };
    line(b"loop value", r as i64);
    for k in 0..=5 {
        out_u64(k);
        out(b" ");
    }
    nl();
    0
}
