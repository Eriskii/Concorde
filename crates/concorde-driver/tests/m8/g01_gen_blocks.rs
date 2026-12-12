//@ edition: 2024
// `gen` blocks are iterators: `yield` gives the items, locals live across yields and are dropped when the block ends
// or when the iterator is dropped part-way.
#![feature(gen_blocks)]

struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}

fn evens(limit: u32) -> impl Iterator<Item = u32> {
    gen move {
        let _guard = D("evens");
        let mut i = 0;
        while i < limit {
            if i % 2 == 0 {
                yield i;
            }
            i += 1;
        }
    }
}

fn main() {
    let v: Vec<u32> = evens(9).collect();
    println!("{v:?}");
    let mut it = evens(100);
    println!("{:?} {:?}", it.next(), it.next());
    drop(it);
    let words = ["a", "bb", "ccc"];
    let lens = gen {
        for w in words.iter() {
            yield (w.as_bytes().len(), *w);
        }
    };
    for (n, w) in lens {
        println!("{w}: {n}");
    }
    let mut g = gen { yield 1; };
    println!("{:?} {:?} {:?}", g.next(), g.next(), g.next());
}
