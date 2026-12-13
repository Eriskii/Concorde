//@ edition: 2018
// httparse's macros (edition 2018): `$pat:pat` is `pat_param` in a macro of a 2015 or 2018 crate, so `$pat:pat |?
// $ret:expr` stops before the `|` (the arm never matched: "unexpanded macro"); and `expect!(..);` as a statement,
// which expands to another `expect!(..)` and then to a `match`, gives that `match` its semicolon (it was a tail that
// must be `()`: "literal pattern of a non-scalar").
#[derive(Debug)]
enum Status<T> {
    Complete(T),
    Partial,
}
#[derive(Debug)]
enum Error {
    NewLine,
    Token,
}
struct Bytes<'a> {
    s: &'a [u8],
    i: usize,
}
impl<'a> Bytes<'a> {
    fn next(&mut self) -> Option<u8> {
        let b = self.s.get(self.i).copied();
        self.i += 1;
        b
    }
    fn slice(&mut self) {}
}
macro_rules! next {
    ($bytes:ident) => ({
        match $bytes.next() {
            Some(b) => b,
            None => return Ok(Status::Partial)
        }
    })
}
macro_rules! expect {
    ($bytes:ident.next() == $pat:pat => $ret:expr) => {
        expect!(next!($bytes) => $pat |? $ret)
    };
    ($e:expr => $pat:pat |? $ret:expr) => {
        match $e {
            v@$pat => v,
            _ => return $ret
        }
    };
}
macro_rules! newline {
    ($bytes:ident) => ({
        match next!($bytes) {
            b'\r' => {
                expect!($bytes.next() == b'\n' => Err(Error::NewLine));
                $bytes.slice();
            },
            b'\n' => {
                $bytes.slice();
            },
            _ => return Err(Error::NewLine)
        }
    })
}
fn parse(s: &[u8]) -> Result<Status<u8>, Error> {
    let mut bytes = Bytes { s, i: 0 };
    let first = expect!(bytes.next() == b'A'..=b'Z' => Err(Error::Token));
    newline!(bytes);
    Ok(Status::Complete(first))
}
fn main() {
    println!("{:?} {:?} {:?}", p1(b'a'), p2(b'b'), p3(b'a'));
    for s in [&b"G\r\n"[..], b"H\n", b"x\n", b"Q\r", b"Q\rz", b"Q"] {
        println!("{:?}", parse(s));
    }
}
fn get(v: u8) -> Option<u8> {
    Some(v)
}
macro_rules! next2 {
    ($x:ident) => ({
        match get($x) {
            Some(b) => b,
            None => return Err(())
        }
    })
}
macro_rules! expect2 {
    ($x:ident.next() == $pat:pat => $ret:expr) => {
        expect2!(next2!($x) => $pat |? $ret)
    };
    ($e:expr => $pat:pat |? $ret:expr) => {
        match $e {
            v@$pat => v,
            _ => return $ret
        }
    };
}
fn p1(x: u8) -> Result<u8, ()> {
    expect2!(x.next() == b'a' => Err(()));
    Ok(1)
}
fn p2(x: u8) -> Result<u8, ()> {
    expect2!(next2!(x) => b'a' |? Err(()));
    Ok(2)
}
fn p3(x: u8) -> Result<u8, ()> {
    expect2!(x => b'a' |? Err(()));
    Ok(3)
}
