//@ editions: 2015 2018
// Before edition 2021 a `pat` fragment is `pat_param`: it stops at a top-level `|`, so `$($pat:pat)|+` matches each
// alternative and the transcriber makes one arm per pattern (docs/TYPES.md, rule 506); taking `Ok(i) | Err(i)` as one
// or-pattern bound `i` to two types.
macro_rules! match_any {
    ( $expr:expr , $( $( $pat:pat )|+ => $expr_arm:expr ),+ ) => {
        match $expr {
            $(
                $( $pat => $expr_arm, )+
            )+
        }
    };
}

macro_rules! count_pats {
    ($($p:pat)|+) => { 0 $(+ { let _ = stringify!($p); 1 })+ };
}

fn main() {
    let result: Result<i64, i32> = Err(42);
    let int: i64 = match_any!(result, Ok(i) | Err(i) => i.into());
    println!("{}", int);
    let ok: Result<i64, i32> = Ok(7);
    let int: i64 = match_any!(ok, Ok(i) | Err(i) => i.into());
    println!("{}", int);
    println!("{}", count_pats!(Some(1) | None | Some(_)));
}
