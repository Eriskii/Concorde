// Hygiene of locals and `macro_rules!` declared in bodies (tests/ui `hygiene/hygiene.rs`, `hygiene/issue-29746.rs`):
// such a macro's body sees the locals visible where it is declared, not one declared after it with the same name
// (the resolver took the nearest binding once the macro's mark was off: `let x = 0; macro_rules! m {..x..}
// let x = 1; m!()` read 1), through macros made by macros; and one pattern may bind two `x`s of different
// expansions (they were taken for alternatives of an or-pattern: "unresolved path: x").
fn f() -> i32 {
    let x = 0;
    macro_rules! foo {
        () => {
            x
        };
    }
    let x = 1;
    foo!() * 10 + x
}

fn g() -> ((i32, i32), (i32, i32), (i32, i32), (i32, i32)) {
    let x = 0;
    macro_rules! m {
        ($m1:ident, $m2:ident, $x:ident) => {
            macro_rules! $m1 { () => { ($x, x) } }
            let x = 1;
            macro_rules! $m2 { () => { ($x, x) } }
        };
    }
    let x = 2;
    m!(m2, m3, x);
    let x = 3;
    let a = (m2!(), m3!());
    let x = 4;
    m!(m4, m5, x);
    let _ = x;
    (a.0, a.1, m4!(), m5!())
}

fn interpolated_pattern() -> (i32, i32) {
    let x = 0;
    macro_rules! m {
        ($p:pat, $e:expr) => {{
            let $p = 1;
            (x, $e)
        }};
    }
    m!(x, x)
}

fn match_hygiene() -> Vec<(i32, i32)> {
    let x = 0;
    let mut out = vec![];
    macro_rules! m {
        ($p:pat, $e:expr) => {
            for result in &[Ok(1), Err(2)] {
                match *result {
                    $p => out.push(($e, x)),
                    Err(x) => out.push(($e, x)),
                }
            }
        };
    }
    let x = 5;
    m!(Ok(x), x);
    let _ = x;
    out
}

macro_rules! zip {
    ([$a:expr, $b:expr, $($rest:expr),*]) => {
        zip!([$($rest),*], $a.zip($b), (x,y), [x,y])
    };
    ([$a:expr, $($rest:expr),*], $zip:expr, $pat:pat, [$($flat:expr),*]) => {
        zip!([$($rest),*], $zip.zip($a), ($pat,x), [$($flat),*, x])
    };
    ([], $zip:expr, $pat:pat, [$($flat:expr),+]) => {
        $zip.map(|$pat| ($($flat),+))
    };
    ([$a:expr], $zip:expr, $pat:pat, [$($flat:expr),*]) => {
        zip!([$a,], $zip, $pat, [$($flat),*])
    };
}

fn main() {
    println!("{}", f());
    println!("{:?}", g());
    println!("{:?}", interpolated_pattern());
    println!("{:?}", match_hygiene());
    let p1 = vec![1i32, 2].into_iter();
    let p2 = vec!["10", "20"].into_iter();
    let p3 = vec![100u16, 200].into_iter();
    let p4 = vec![1000i64, 2000].into_iter();
    println!("{:?}", zip!([p1, p2, p3, p4]).collect::<Vec<_>>());
}
