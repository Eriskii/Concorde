// Strict after the merge (docs/TYPES.md rules 660, 664):
// - A `!` scrutinee is a diverging variable its patterns decide: `match return 5 { () | () => {} }`, a tuple pattern
//   that decides the element types, every arm meeting one variable (`5u8 => 1, x => x`).
// - A projection rooted at a parameter through a reference is rigid: with `&'a I1: IntoIterator<Item = E1>` and
//   `&'b I2: IntoIterator<Item = E2>` (strsim's `generic_jaro`), `for y in b.into_iter()` was ambiguous between the
//   two where-clauses, and the item bound of one gave its `Item` to the other.
#![allow(unreachable_code, unused_variables, unreachable_patterns)]

fn or_pattern(c: bool) -> i32 {
    if c {
        match return 5 {
            () | () => {}
        }
    }
    6
}

fn tuple_decides(c: bool) -> i32 {
    if c {
        match return 10 {
            (a, b) => {
                let _: (u8, u16) = (a, b);
            }
        }
    }
    11
}

fn one_variable(c: bool) -> u8 {
    if c {
        match panic!("not reached") {
            5u8 => 1,
            x => x,
        }
    } else {
        7
    }
}

fn ref_pattern(c: bool) -> i32 {
    if c {
        match return 18 {
            &(x, 3u8) => {
                let _: u16 = x;
            }
            _ => {}
        }
    }
    19
}

fn generic_jaro<'a, 'b, Iter1, Iter2, Elem1, Elem2>(a: &'a Iter1, b: &'b Iter2) -> usize
where
    &'a Iter1: IntoIterator<Item = Elem1>,
    &'b Iter2: IntoIterator<Item = Elem2>,
    Elem1: PartialEq<Elem2>,
{
    let a_len = a.into_iter().count();
    let mut n = 0;
    for (i, x) in a.into_iter().enumerate() {
        for y in b.into_iter() {
            if x == y {
                n += i + 1;
            }
        }
    }
    a_len * 100 + n
}

struct Chars(String);

impl<'a> IntoIterator for &'a Chars {
    type Item = char;
    type IntoIter = std::str::Chars<'a>;
    fn into_iter(self) -> Self::IntoIter {
        self.0.chars()
    }
}

fn main() {
    println!("{} {} {} {}", or_pattern(true), tuple_decides(true), one_variable(false), ref_pattern(true));
    println!("{}", generic_jaro(&Chars("hello".into()), &Chars("world".into())));
    println!("{}", generic_jaro(&vec![1, 2, 3], &vec![3, 2]));
}
