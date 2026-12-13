// A guard that fails for one alternative of an or-pattern tries the arm with the next alternative before the next arm
// (rustc's candidates; with several or-patterns the last one's alternatives first). The arm took only the first
// alternative that matched: `(a, _) | (_, a) if a > 10` on `(3, 42)` fell through.
fn search(target: (bool, bool, bool)) -> u32 {
    let x = ((false, true), (false, true), (false, true));
    let mut guard_count = 0;
    match x {
        ((a, _) | (_, a), (b @ _, _) | (_, b @ _), (c @ false, _) | (_, c @ true))
            if {
                guard_count += 1;
                (a, b, c) == target
            } =>
        {
            guard_count
        }
        _ => 0,
    }
}

fn first_big(v: (i32, i32)) -> &'static str {
    match v {
        (a, _) | (_, a) if a > 10 => "big",
        _ => "small",
    }
}

fn main() {
    println!("{} {} {}", first_big((3, 42)), first_big((42, 3)), first_big((1, 2)));
    match Some((3, 42)) {
        Some((a, _) | (_, a)) if a > 10 => println!("inner {a}"),
        _ => println!("none"),
    }
    let mut seen = vec![];
    match Some((1, 2)) {
        Some((a, _)) | Some((_, a))
            if {
                seen.push(a);
                false
            } => {}
        _ => {}
    }
    println!("{seen:?}");
    for t in [(false, false, false), (false, true, true), (true, false, true), (true, true, true)] {
        print!("{} ", search(t));
    }
    println!();
}
