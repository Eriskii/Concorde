// `?` in a closure whose return type its body decides later (winnow's `dispatch!`: `let c = peek(any).parse_next(i)?;`
// then match arms of type `Result<_, ErrMode<ContextError>>`): the operand's error type waits for the return type and
// meets it through `From` (it stayed a variable: "layout of Result<u8, _>").
#[derive(Debug, Default)]
struct MyErr(u32);

fn peek<E: Default>(i: &mut &[u8]) -> Result<u8, E> {
    i.first().copied().ok_or_else(E::default)
}

fn digit(i: &mut &[u8]) -> Result<u8, MyErr> {
    match i.first() {
        Some(c) if c.is_ascii_digit() => {
            let c = *c;
            *i = &i[1..];
            Ok(c - b'0')
        }
        _ => Err(MyErr(1)),
    }
}

fn run<O, E, P: FnMut(&mut &[u8]) -> Result<O, E>>(mut p: P, mut s: &[u8]) -> (Result<O, E>, usize) {
    let r = p(&mut s);
    (r, s.len())
}

fn main() {
    let f = |i: &mut &[u8]| {
        let c = peek(i)?;
        match c {
            b'0'..=b'9' => digit(i),
            _ => Err(MyErr(c as u32)),
        }
    };
    println!("{:?}", run(f, b"7x"));
    println!("{:?}", run(f, b"x"));
    println!("{:?}", run(f, b""));
}
