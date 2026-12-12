// Macro-substituted expressions keep their grouping: an `$e:expr` is one operand wherever it is placed
// (rustc wraps it in invisible parentheses). Each line is compared with rustc's build.
macro_rules! borrow_val { ($e:expr) => { *(&$e) } }
macro_rules! size_of_ref { ($e:expr) => { std::mem::size_of_val(&$e) } }
macro_rules! neg { ($e:expr) => { -$e } }
macro_rules! not { ($e:expr) => { !$e } }
macro_rules! to_u8 { ($e:expr) => { $e as u8 } }
macro_rules! times3 { ($e:expr) => { $e * 3 } }
macro_rules! shl1 { ($e:expr) => { $e << 1 } }
macro_rules! ones { ($e:expr) => { $e.count_ones() } }
macro_rules! first { ($e:expr) => { $e[0] } }
macro_rules! field0 { ($e:expr) => { $e.0 } }
macro_rules! deref { ($e:expr) => { *$e } }
macro_rules! call { ($f:expr, $x:expr) => { $f($x) } }
macro_rules! range_len { ($a:expr, $b:expr) => { ($a..$b).len() } }
macro_rules! twice { ($e:expr) => { times3!($e) + neg!($e) } }
macro_rules! sub { ($a:expr, $b:expr) => { $a - $b } }
macro_rules! try_it { ($e:expr) => { $e? } }

fn parse(s: &str) -> Result<i32, std::num::ParseIntError> {
    Ok(try_it!(s.parse::<i32>()) * 2)
}

fn main() {
    let x = 2.5f64;
    let y = 7i32;
    let v = [5u16, 6, 7];
    let t = (9i64, 1u8);
    let r = &&41i32;
    println!("{}", borrow_val!(x as f32));
    println!("{}", size_of_ref!(x as f32));
    println!("{}", size_of_ref!(y as i8));
    println!("{}", neg!(1 + 2));
    println!("{}", neg!(y as i64 - 10));
    println!("{}", not!(1 == 2));
    println!("{}", not!(y as u8));
    println!("{}", to_u8!(300 + 1));
    println!("{}", to_u8!(-1i32 as u32 >> 1));
    println!("{}", times3!(1 + 2));
    println!("{}", times3!(y as i64 as i32));
    println!("{}", shl1!(1 + 2));
    println!("{}", ones!(y as u8));
    println!("{}", ones!(3u32 + 4));
    println!("{}", first!(if y > 0 { v } else { [0; 3] }));
    println!("{}", field0!(if y > 0 { t } else { (0, 0) }));
    println!("{}", deref!(*r));
    println!("{}", call!(|z: i32| z * 10, y - 1));
    println!("{}", range_len!(1 + 1, 3 * 3));
    println!("{}", twice!(y - 2));
    println!("{}", sub!(10, 4 - 1));
    println!("{}", sub!(y as i64, -3i64));
    println!("{:?} {}", parse("21"), parse("x").is_err());
}
