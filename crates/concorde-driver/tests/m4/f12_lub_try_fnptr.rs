// Typing and lowering details rustc decides by expectation or by its obligations, each of which stubbed or
// miscompiled std or user code: arms that are different fn items meet at a fn pointer; `?` in a `try` block goes to
// the block; fn pointers compare through `FnPtr::addr`; a byte string compared with `Option<&[u8]>` unsizes (Path's
// `extension`); a method's `T: Borrow<?Q>` decides `?Q` before `&&T` coerces (`set.contains(&x)`); a selected impl's
// nested obligation decides a literal's type (`product` of `Result`s).
#![feature(try_blocks)]
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::CStr;
use std::path::Path;

fn yes(x: u8) -> u8 {
    x + 1
}
fn no(x: u8) -> u8 {
    x
}
fn pick(c: bool) -> u8 {
    let f: fn(u8) -> u8 = if c { yes } else { no };
    let g = if c { yes } else { no };
    let h = match c as u8 {
        0 => no,
        1 => yes,
        _ => unreachable!(),
    };
    f(10) + g(20) + h(30)
}
fn generic_pick<T, S>() -> u8 {
    let f: fn(u8) -> u8 = const { if size_of::<T>() == size_of::<S>() { yes } else { no } };
    f(5)
}

fn parse_sum(a: &str, b: &str) -> Option<i64> {
    let r: Option<i64> = try { a.parse::<i64>().ok()? + b.parse::<i64>().ok()? };
    r
}
fn checked(xs: &[u32]) -> Result<u32, String> {
    let total: Result<u32, String> = try {
        let mut t = 0u32;
        for &x in xs {
            t = t.checked_add(x).ok_or_else(|| format!("overflow at {x}"))?;
        }
        t
    };
    total.map(|t| t * 2)
}

fn has<T: Ord>(s: &BTreeSet<T>, x: &T) -> bool {
    s.contains(&x)
}

fn main() {
    println!("{} {} {}", pick(true), pick(false), generic_pick::<u32, i32>() + generic_pick::<u8, u64>());
    println!("{:?} {:?} {:?}", parse_sum("4", "5"), parse_sum("4", "x"), parse_sum("", "1"));
    println!("{:?} {:?}", checked(&[1, 2, 3]), checked(&[u32::MAX, 1]));

    let fs: [fn(u8) -> u8; 3] = [yes, no, yes];
    println!("{} {} {}", fs[0] == fs[2], fs[0] == fs[1], fs[1] != fs[2]);
    let mut by_fn: BTreeMap<usize, u8> = BTreeMap::new();
    by_fn.insert(fs[0] as usize, 1);
    by_fn.insert(fs[2] as usize, 2);
    println!("{}", by_fn.len());

    for p in ["a/b.tar.gz", "noext", ".hidden", "dir/..", "x.", "/"] {
        let p = Path::new(p);
        println!("{:?} {:?} {:?}", p.file_stem(), p.extension(), p.with_extension("rs"));
    }

    let a: BTreeSet<i32> = [1, 2, 3, 4].into_iter().collect();
    let b: BTreeSet<i32> = [3, 4, 5].into_iter().collect();
    println!("{} {}", has(&a, &3), has(&b, &1));
    println!("{:?} {:?}", a.intersection(&b).collect::<Vec<_>>(), a.difference(&b).collect::<Vec<_>>());

    let (c1, c2) = (c"abc", c"abd");
    println!("{:?} {:?} {}", c1.partial_cmp(c2), c2.cmp(c1), c1 < c2);
    let _: &CStr = c1;

    let p: Result<i64, String> = [Ok(2), Ok(5)].into_iter().product();
    let s: Option<u16> = [Some(300), Some(400)].into_iter().sum();
    let q: Result<i8, ()> = [Ok(-3), Err(()), Ok(1)].into_iter().sum();
    println!("{:?} {:?} {:?}", p, s, q);
}
