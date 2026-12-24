//! Every stable macro that std, core and alloc export, each where it can stand. (Not `naked_asm!`: Concorde cannot do
//! naked functions yet.)
use std::fmt::Write;
use std::future::Future;
use std::panic::catch_unwind;
use std::pin::pin;
use std::task::{Context, Poll, Waker, ready};

thread_local! {}
thread_local!(static PLAIN: u32 = 5);
std::thread_local! {
    #[allow(dead_code)]
    pub(crate) static WITH_ATTRIBUTE: String = String::from("made late");
    static ONE_MORE: u8 = const { 9 };
}
core::arch::global_asm!(".p2align 2");
std::cfg_select! {
    unix => { const SYSTEM: &str = "unix"; }
    _ => { compile_error!("this set runs on unix"); }
}

#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[repr(C)]
struct All {
    a: u8,
    b: u32,
}

struct Twice(u32);
impl Future for Twice {
    type Output = u32;
    fn poll(mut self: std::pin::Pin<&mut Self>, _: &mut Context<'_>) -> Poll<u32> {
        self.0 += 1;
        let v = ready!(if self.0 > 1 { Poll::Ready(self.0) } else { Poll::Pending });
        Poll::Ready(v * 10)
    }
}

fn message(f: impl FnOnce() + std::panic::UnwindSafe) -> String {
    let e = catch_unwind(f).unwrap_err();
    e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap()
}

pub fn all() {
    println!("{} {} {}", PLAIN.with(|p| *p), WITH_ATTRIBUTE.with(String::len), ONE_MORE.with(|o| *o));
    thread_local!(static IN_A_FUNCTION: std::cell::Cell<i8> = const { std::cell::Cell::new(-1) });
    println!("{SYSTEM} {}", IN_A_FUNCTION.replace(1) + IN_A_FUNCTION.get());

    std::panic::set_hook(Box::new(|_| {}));
    println!("{}", message(|| assert!(1 > 2)));
    println!("{}", message(|| assert!(1 > 2, "with {}", "text")));
    println!("{}", message(|| assert_eq!(1, 2)));
    println!("{}", message(|| assert_ne!(3, 3, "both {}", 3)));
    println!("{}", message(|| std::assert_matches!(Some(1), None)));
    println!("{}", message(|| panic!("{:>5}|", 7)));
    println!("{}", message(|| std::panic!("plain")));
    println!("{}", message(|| todo!()));
    println!("{}", message(|| unimplemented!("later {}", 1)));
    println!("{}", message(|| unreachable!("never {}", 2)));
    println!("{}", message(|| core::unreachable!()));
    debug_assert!(true);
    debug_assert_eq!(1, 1);
    debug_assert_ne!(1, 2);
    std::debug_assert_matches!(Some(1), Some(_));
    let _ = std::panic::take_hook();

    println!("{} {} {} {}", line!(), column!(), file!(), module_path!());
    println!("{} {} {:?}", concat!("a", 1, 2.5, true), stringify!(a  +  b), option_env!("NOT_SET_ANYWHERE"));
    println!("{} {}", include_str!("text.txt").trim(), include_bytes!("text.txt").len());
    println!("{} {}", matches!(3, 1..=5 if SYSTEM.len() == 4), cfg!(target_pointer_width = "64"));
    // (Each macro exists for its own processor only: anywhere else it is an error, also behind `if cfg!(..)`.)
    #[cfg(target_arch = "aarch64")]
    println!("{}", std::arch::is_aarch64_feature_detected!("neon"));
    #[cfg(target_arch = "x86_64")]
    println!("{}", std::arch::is_x86_feature_detected!("sse2"));

    let mut s = format!("{:03}", 7);
    write!(s, "-{}", 8).unwrap();
    writeln!(s, "-{}", format_args!("{:?}", 'c')).unwrap();
    print!("{s}");
    eprint!("on the other ");
    eprintln!("stream");
    println!("{:?} {:?}", vec![1; 3], vec![dbg!(4 + 1), 6]);

    let mut x = All { a: 1, b: 2 };
    let (p, q) = (std::ptr::addr_of!(x.b), std::ptr::addr_of_mut!(x.a));
    unsafe {
        *q = 8;
        println!("{} {:?} {}", *p, x, std::mem::offset_of!(All, b));
        std::arch::asm!("nop");
    }
    let mut f = pin!(Twice(0));
    let mut cx = Context::from_waker(Waker::noop());
    println!("{:?} {:?}", f.as_mut().poll(&mut cx), f.as_mut().poll(&mut cx));
}
