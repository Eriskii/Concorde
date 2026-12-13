// Expander details from tests/ui `macros/`: metavariables are compared with hygiene (a macro made by a macro may have
// two `$arg`s of different expansions: "duplicate matcher binding", `hygiene/macro-metavars-legacy.rs`); a cfg
// predicate passed as `$e:expr` keeps its invisible parentheses and is still a predicate (`cfg_select! { $e => .. }`,
// `#[cfg_attr($e, ..)]`: `macros/cfg_select-expr.rs`); `line!` / `column!` / `file!` report the outermost call that
// wrote the call's tokens (rustc's `expansion_cause`: `assert_eq!(column!(), ..)` is `column!`'s own column, it was
// `assert_eq!`'s); an `include!` path continued over lines (`"a.\<newline> b"`; the loader did not unescape it).
#![feature(rustc_attrs)]

macro_rules! make_mac {
    ( $($dollar:tt $arg:ident),+ ) => {
        macro_rules! mac {
            ( $($dollar $arg : ident),+ ) => {
                $( $dollar $arg )-+
            }
        }
    }
}

macro_rules! show_hygiene {
    ( $dollar:tt $arg:ident ) => {
        make_mac!($dollar $arg, $dollar arg);
    }
}

show_hygiene!( $arg );

// The marks of a transparent macro do not count (`hygiene/macro-metavars-transparent.rs`).
#[rustc_macro_transparency = "transparent"]
macro_rules! k {
    ($($s:tt)*) => {
        macro_rules! mm {
            ($y:tt) => {
                $($s)*
            }
        }
    }
}

k!(1 + $y);

macro_rules! pick {
    ($e:expr, $n:ident) => {
        cfg_select! {
            $e => {
                #[cfg_attr($e, allow(non_snake_case))]
                fn $n() -> &'static str { "yes" }
            }
            _ => {
                fn $n() -> &'static str { "no" }
            }
        }
    };
}
pick!(true, a_true);
pick!(any(false, unix), a_unix);
pick!(all(unix, target_os = "windows"), a_windows);

macro_rules! indirect_line { () => ( line!() ) }
macro_rules! pass { ($e:expr) => { $e } }
macro_rules! two { () => { (line!(), column!()) } }
macro_rules! outer { () => { two!() } }

fn main() {
    let x = 5;
    let y = 3;
    println!("{}", mac!(x, y));
    println!("{}", mm!(x));
    println!("{} {} {}", a_true(), a_unix(), a_windows());
    println!("{} {}", line!(), column!());
    println!("{}", pass!(column!()));
    println!("{}", indirect_line!());
    println!("{:?}", pass!((line!(),
        column!())));
    println!("{:?} {:?} {:?}", two!(), outer!(), pass!(outer!()));
    println!("{}", file!());
    println!("{}", include!("f54_include/conti\
                             nued.in"));
}
