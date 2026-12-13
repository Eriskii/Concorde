// Expander and hygiene: raw identifiers begin `expr` / `ty` / `pat` fragments (`assert_eq!(1, r#struct)`), derives
// write keyword-named fields and variants raw (Debug prints them plain), labels are hygienic (a `break 'x` from a
// macro's call site leaves the call site's loop), `cfg(version(..))`.
#![feature(cfg_version)]

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
struct HasKeywordField {
    r#struct: u32,
    r#fn: i8,
}

#[derive(Debug, PartialEq)]
enum E {
    r#loop(u8),
    r#match { r#in: bool },
}

macro_rules! loop_x {
    ($e:expr) => {
        'x: loop {
            $e
        }
    };
}

macro_rules! run_once {
    ($e:expr) => {
        'x: for _ in 0..1 {
            $e
        }
    };
}

macro_rules! own_label {
    ($n:expr) => {{
        let mut i = 0;
        'x: loop {
            i += 1;
            if i == $n {
                break 'x i * 10;
            }
        }
    }};
}

fn r#match(r#if: u32) -> u32 {
    r#if + 1
}

#[cfg(version("1.50"))]
const NEW: bool = true;
#[cfg(not(version("1.50")))]
const NEW: bool = false;

fn main() {
    let r#struct = 1;
    assert_eq!(1, r#struct);
    let k = HasKeywordField { r#struct: 3, r#fn: -1 };
    println!("{:?} {:?} {}", k, HasKeywordField::default(), r#match(4));
    println!("{:?} {:?}", E::r#loop(2), E::r#match { r#in: true });
    assert_eq!(E::r#loop(2), E::r#loop(2));

    let mut log = vec![];
    'x: for i in 0..3 {
        loop_x!(break 'x);
        log.push(i);
    }
    'x: for i in 0..2 {
        run_once!(continue 'x);
        log.push(10 + i);
    }
    let mut n = 0;
    'x: loop {
        n += 1;
        loop_x!(break 'x);
    }
    println!("{log:?} {n} {}", own_label!(3));
    println!("{} {} {}", NEW, cfg!(version("1.1")), cfg!(version("1.100")));
}
