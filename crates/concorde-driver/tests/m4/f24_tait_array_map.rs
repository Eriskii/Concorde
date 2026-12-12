// Type alias `impl Trait` (TYPES.md rule 75): std's `SplitPaths` (`env::split_paths`) and `Backtrace` (its
// `LazyResolve`) check, lay out and run; `[T; N]::map` (through `try_map`, whose `Drain` is called through `&mut Drain`'s
// own `FnMut` impl, and `try_from_fn`'s `ControlFlow` with an uninhabited residual); rigid projections and
// `vec_deque` collection (rules 72-74).
#![feature(backtrace_frames)]
use std::backtrace::{Backtrace, BacktraceStatus};
use std::collections::VecDeque;
use std::path::PathBuf;

fn main() {
    let paths: Vec<PathBuf> = std::env::split_paths("/usr/bin::/bin:/opt/x y").collect();
    println!("{paths:?}");
    let mut sp = std::env::split_paths("a:b");
    println!("{:?} {:?} {:?}", sp.size_hint(), sp.next(), sp.next());
    let d = Backtrace::disabled();
    println!("{} {}", d, d.status() == BacktraceStatus::Disabled);
    let b = Backtrace::force_capture();
    println!("{} {}", b.status() == BacktraceStatus::Captured, !b.frames().is_empty());

    let a = [1u16, 2, 3].map(|x| x * 2);
    let s = ["a", "bb", "ccc"].map(str::len);
    let names = [String::from("x"), String::from("yz")].map(|s| s + "!");
    println!("{a:?} {s:?} {names:?}");

    let dq: VecDeque<u8> = (1..5).collect();
    let dq2: VecDeque<u8> = vec![9, 8].into_iter().collect();
    let sum = dq.clone().into_iter().try_fold(0u32, |acc, x| acc.checked_add(x as u32));
    let rsum = dq2.clone().into_iter().try_rfold(0u32, |acc, x| Some(acc * 10 + x as u32));
    println!("{dq:?} {dq2:?} {sum:?} {rsum:?}");
}
