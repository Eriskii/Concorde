// Enum discriminants given by any const expression: blocks, closures in tuples, indexing and dereferencing consts,
// other variants (also later ones), macro fragments; the ones the ADT table cannot read from their tokens are
// evaluated as anonymous consts of their variants.
const FOO: isize = 42;

#[repr(u8)]
enum Block {
    Bar = {
        let x = 1;
        x + 2
    },
    Next,
}

#[allow(unused_variables)]
enum Tuple {
    Bar = (|x: i32| {}, 42).1,
}

enum Index {
    Boo = *[&FOO; 4][3],
}

enum Fwd {
    X = Fwd::Y as isize * 2,
    Y = 9,
}

enum Back {
    X = 42,
    Y = Back::X as isize - 3,
}

const fn pick(i: usize) -> i64 {
    [5, -7, 11][i]
}

#[repr(i64)]
#[derive(Debug, Clone, Copy, PartialEq)]
enum Called {
    A = pick(1),
    B,
    C = pick(2) * 2,
}

macro_rules! numbered {
    ($name:ident { $($v:ident = $e:expr,)* }) => {
        #[derive(Debug, PartialEq)]
        enum $name { $($v = $e,)* }
    };
}

numbered!(Change { Down = -1, None = 0, Up = 1, });

fn main() {
    println!("{} {}", Block::Bar as u8, Block::Next as u8);
    println!("{}", Tuple::Bar as usize);
    println!("{}", Index::Boo as isize);
    println!("{} {}", Fwd::X as isize, Fwd::Y as isize);
    println!("{} {}", Back::X as isize, Back::Y as isize);
    println!("{} {} {}", Called::A as i64, Called::B as i64, Called::C as i64);
    println!("{:?}", [Called::C, Called::A].iter().map(|c| *c == Called::B).collect::<Vec<_>>());
    println!("{:?} {}", Change::Down, Change::Up as i8 - Change::Down as i8);
    println!("{}", std::mem::size_of::<Called>());
}
