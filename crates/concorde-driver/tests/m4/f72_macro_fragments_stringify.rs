// Macro fragments of tests/ui `macros/stringify.rs` (which failed to build: "unexpanded macro"): `;` is a `stmt` (the
// empty statement), the `guard` fragment (`macro_guard_matcher`: `if` and a guard condition, let chains included),
// outer attributes inside an `expr` fragment (`#[a] 1`, `x || #[b] 2`), `&raw const x` and `&raw mut x` as one
// `expr`, `do yeet x`, and an empty `vis` passed on to another macro (rustc keeps it as an invisible group, which the
// other macro's `$v:vis` matches).
//@ edition: 2024
#![feature(macro_guard_matcher, stmt_expr_attributes, yeet_expr)]
#![allow(unused)]

macro_rules! stmt { ($stmt:stmt) => { stringify!($stmt) }; }
macro_rules! expr { ($expr:expr) => { stringify!($expr) }; }
macro_rules! vis { ($vis:vis) => { stringify!($vis) }; }
macro_rules! guard { ($guard:guard) => { stringify!($guard) }; }
macro_rules! expr_ptr { ($e:expr) => { $e }; }

macro_rules! classify {
    ($e:expr, $($p:pat $g:guard => $r:expr),+ $(,)?) => {
        match $e {
            $($p $g => $r,)+
            _ => "other",
        }
    };
}

macro_rules! inherited_vis { ($vis:vis struct) => { vis!($vis) }; }

macro_rules! fields {
    ($name:ident { $($v:vis $f:ident: $t:ty),* }) => {
        struct $name { $($v $f: $t),* }
        impl $name {
            fn visibilities() -> Vec<&'static str> {
                vec![$(vis!($v)),*]
            }
        }
    };
}

fields!(Point { pub x: i32, y: i32, pub(crate) z: i32 });

macro_rules! count_stmts {
    ($($s:stmt);*) => { [$(stringify!($s)),*].len() };
}

fn yeets(x: i32) -> Result<i32, String> {
    if x < 0 {
        do yeet format!("negative {x}");
    }
    Ok(x)
}

fn main() {
    println!("[{}] [{}] [{}]", stmt!(;), stmt!(let x = 1), stmt!(#[aa] x .. #[bb] 2));
    println!("[{}]", guard!(if let Some(x) = Some(Some(1)) && let Some(y) = x && y == 1));
    println!("[{}] [{}]", guard!(if true), expr!(#[attr] {}));
    for v in [Some(1), Some(5), None] {
        println!("{}", classify!(v, Some(x) if x > 2 => "big", Some(x) if let 1 = x => "one", None if true => "none"));
    }
    println!("[{}] [{}]", expr!(#[aa] 1 + 2), expr!(x || #[bb] 2));
    let mut n = 7;
    let p = expr_ptr!(&raw const n);
    let q = expr_ptr!(&raw mut n);
    unsafe { *q += 1 };
    println!("{} {}", unsafe { *p }, expr!(&raw mut n));
    println!("{:?} {:?} {}", yeets(3), yeets(-2), expr!(do yeet 0));
    println!("[{}] [{}]", inherited_vis!(struct), inherited_vis!(pub(crate) struct));
    println!("{:?}", Point::visibilities());
    let _ = Point { x: 1, y: 2, z: 3 };
    println!("{}", count_stmts!(let a = 1; ;; a + 1));
}
