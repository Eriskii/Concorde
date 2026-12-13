// A const borrowed by an autoref (`TEST_DATA.len()`, `CONST == x`) is promoted, as rustc promotes `&CONST`: the
// reference points at the constant's data, not at a copy in the frame (a 32 MiB array made `main`'s frame too big
// for the back end, tests/ui `mir/mir_heavy_promoted.rs`; 9 MiB here, more than the main thread's stack). Its
// evaluation builds the array in a const evaluation frame bigger than the evaluator's first stack, and an array
// repeat fills by doubling copies (one element per iteration was 50M steps over budget).
use std::cell::Cell;

const BIG: [u8; 9 << 20] = [7; 9 << 20];
const PAIRS: [(u16, u8); 13] = [(300, 9); 13];
const WORDS: [&str; 3] = ["a", "bc", "def"];
const LIMIT: u32 = 1234;
const CELL: Cell<u32> = Cell::new(5);
const EMPTY: Vec<u8> = Vec::new();

struct Wrap([u64; 4]);

impl Wrap {
    const ONES: Wrap = Wrap([1; 4]);

    fn total(&self) -> u64 {
        self.0.iter().sum()
    }
}

fn fill<T: Copy>(x: T, n: usize) -> Vec<T> {
    let a = [x; 37];
    a[..n].to_vec()
}

fn main() {
    println!("{}", BIG.len());
    println!("{:?} {:?}", BIG.first(), BIG.last());
    println!("{}", BIG.iter().map(|&b| b as u64).sum::<u64>());
    println!("{:?}", PAIRS.first());
    println!("{}", PAIRS.iter().map(|p| p.0 as u32 + p.1 as u32).sum::<u32>());
    println!("{}", WORDS.concat());
    println!("{}", WORDS == ["a", "bc", "def"]);
    println!("{}", LIMIT.to_string());
    println!("{}", LIMIT.leading_zeros());
    CELL.set(9);
    println!("{}", CELL.get());
    println!("{}", EMPTY.len());
    println!("{}", Wrap::ONES.total());

    for n in [0, 1, 9, 16, 17, 33, 37] {
        let v = fill((n as u8, 0xabcdu16), n);
        println!("{n}: {} {:?}", v.len(), v.last());
    }
    let r = std::hint::black_box(3u32);
    let a = [r; 100];
    let b = [[r as u8; 3]; 21];
    println!("{} {:?}", a.iter().sum::<u32>(), b[20]);
}
