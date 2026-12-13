use once_cell::sync::{Lazy, OnceCell};
use std::collections::HashMap;
use std::sync::Mutex;

static TABLE: Lazy<HashMap<&'static str, u32>> = Lazy::new(|| {
    println!("init TABLE");
    [("one", 1), ("two", 2), ("three", 3)].into_iter().collect()
});

static CELL: OnceCell<String> = OnceCell::new();

lazy_static::lazy_static! {
    static ref SQUARES: Vec<u64> = { println!("init SQUARES"); (0..10).map(|x| x * x).collect() };
    static ref COUNTER: Mutex<u32> = Mutex::new(0);
}

fn main() {
    println!("start");
    println!("{:?} {:?}", TABLE.get("two"), TABLE.get("four"));
    println!("{}", TABLE.len());
    println!("{:?}", CELL.get());
    println!("{}", CELL.get_or_init(|| "first".to_string()));
    println!("{:?}", CELL.set("second".to_string()));
    println!("{:?} {}", &SQUARES[..4], SQUARES.iter().sum::<u64>());
    for _ in 0..3 {
        *COUNTER.lock().unwrap() += 1;
    }
    println!("{}", COUNTER.lock().unwrap());
    let local = once_cell::unsync::Lazy::new(|| 6 * 7);
    println!("{}", *local);
}
