// Opaque types whose arguments hold the caller's inference variables (`opt(one(b'+'))`) as tuple elements of a
// combinator: the solver's opaque environment held the checker's raw variables while the goal was canonicalized, so
// the opaque's bound could not bind the goal's variables (winnow-style `(opt(..), opt(..)).taken()`); corpus3's
// reduction of derive_more's parsers.
use std::marker::PhantomData;
trait Stream: Clone {
    type Slice;
    type Token;
    fn next_token(&mut self) -> Option<Self::Token>;
    fn is(t: &Self::Token, c: u8) -> bool;
    fn take(&mut self, n: usize) -> Self::Slice;
    fn len_(&self) -> usize;
}
impl<'a> Stream for &'a [u8] {
    type Slice = &'a [u8];
    type Token = u8;
    fn next_token(&mut self) -> Option<u8> {
        let (c, rest) = self.split_first()?;
        *self = rest;
        Some(*c)
    }
    fn is(t: &u8, c: u8) -> bool {
        *t == c
    }
    fn take(&mut self, n: usize) -> &'a [u8] {
        let (a, b) = self.split_at(n);
        *self = b;
        a
    }
    fn len_(&self) -> usize {
        self.len()
    }
}
trait Compare<T> {
    fn cmp_(&self, t: T) -> bool;
}
impl<'a, 'b, const N: usize> Compare<&'b [u8; N]> for &'a [u8] {
    fn cmp_(&self, t: &'b [u8; N]) -> bool {
        self.starts_with(&t[..])
    }
}
trait ParserError<I>: Sized {
    fn from_input(i: &I) -> Self;
}
impl<I> ParserError<I> for String {
    fn from_input(_: &I) -> Self {
        String::from("err")
    }
}
trait Parser<I, O, E> {
    fn parse_next(&mut self, i: &mut I) -> Result<O, E>;
    fn void(self) -> Void<Self, I, O, E>
    where
        Self: Sized,
    {
        Void { p: self, _o: PhantomData }
    }
    fn taken(self) -> Taken<Self, I, O, E>
    where
        Self: Sized,
        I: Stream,
    {
        Taken { p: self, _o: PhantomData }
    }
}
struct Taken<P, I, O, E> {
    p: P,
    _o: PhantomData<(I, O, E)>,
}
impl<I: Stream, O, E, P: Parser<I, O, E>> Parser<I, usize, E> for Taken<P, I, O, E> {
    fn parse_next(&mut self, i: &mut I) -> Result<usize, E> {
        let before = i.len_();
        self.p.parse_next(i)?;
        Ok(before - i.len_())
    }
}
struct Void<P, I, O, E> {
    p: P,
    _o: PhantomData<(I, O, E)>,
}
impl<I, O, E, P: Parser<I, O, E>> Parser<I, (), E> for Void<P, I, O, E> {
    fn parse_next(&mut self, i: &mut I) -> Result<(), E> {
        self.p.parse_next(i).map(|_| ())
    }
}
impl<I, O, E, F: FnMut(&mut I) -> Result<O, E>> Parser<I, O, E> for F {
    fn parse_next(&mut self, i: &mut I) -> Result<O, E> {
        self(i)
    }
}
impl<'s, I, E: ParserError<I>, const N: usize> Parser<I, <I as Stream>::Slice, E> for &'s [u8; N]
where
    I: Compare<&'s [u8; N]>,
    I: Stream,
{
    fn parse_next(&mut self, i: &mut I) -> Result<<I as Stream>::Slice, E> {
        if i.cmp_(*self) { Ok(i.take(N)) } else { Err(E::from_input(i)) }
    }
}
impl<I, O1, O2, E, P1, P2> Parser<I, (O1, O2), E> for (P1, P2)
where
    P1: Parser<I, O1, E>,
    P2: Parser<I, O2, E>,
{
    fn parse_next(&mut self, i: &mut I) -> Result<(O1, O2), E> {
        Ok((self.0.parse_next(i)?, self.1.parse_next(i)?))
    }
}
fn opt<Input: Stream, Output, Error, ParseNext>(mut f: ParseNext) -> impl Parser<Input, Option<Output>, Error>
where
    ParseNext: Parser<Input, Output, Error>,
    Error: ParserError<Input>,
{
    move |i: &mut Input| {
        let s = i.clone();
        match f.parse_next(i) {
            Ok(o) => Ok(Some(o)),
            Err(_) => {
                *i = s;
                Ok(None)
            }
        }
    }
}
fn eof<I: Stream, E: ParserError<I>>(i: &mut I) -> Result<(), E> {
    if i.len_() == 0 { Ok(()) } else { Err(E::from_input(i)) }
}
fn one<I: Stream, E: ParserError<I>>(c: u8) -> impl Parser<I, <I as Stream>::Token, E> {
    move |i: &mut I| {
        let s = i.clone();
        match i.next_token() {
            Some(t) if I::is(&t, c) => Ok(t),
            _ => {
                *i = s;
                Err(E::from_input(i))
            }
        }
    }
}
trait Take<I, E>: Parser<I, (), E> + Sized {
    fn count_in(mut self, i: &mut I) -> Result<usize, E>
    where
        I: Stream,
    {
        let before = i.len_();
        self.parse_next(i)?;
        Ok(before - i.len_())
    }
}
impl<I, E, P: Parser<I, (), E>> Take<I, E> for P {}
fn doc(i: &mut &[u8]) -> Result<(), String> {
    (opt(b"x"), eof).void().parse_next(i)
}
fn taken(i: &mut &[u8]) -> Result<usize, String> {
    (opt(one(b'+')), opt(one(b'-'))).taken().parse_next(i)
}
fn signed(i: &mut &[u8]) -> Result<usize, String> {
    (opt(one(b'+')), eof).void().count_in(i)
}
fn main() {
    let mut s: &[u8] = b"x";
    println!("{:?} {:?}", doc(&mut s), s);
    let mut t: &[u8] = b"y";
    println!("{:?}", doc(&mut t));
    for s in [&b"+"[..], b"-", b"+-", b"", b"x"] {
        let mut s = s;
        println!("{:?} {:?}", signed(&mut s), s);
        let mut s2 = s;
        println!("{:?} {:?}", taken(&mut s2), s2);
    }
}
