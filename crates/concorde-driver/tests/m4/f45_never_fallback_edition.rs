// Never-type fallback by edition (TYPES.md rule 320): a diverging type variable nothing else decides (the return type
// of a closure that panics, the output of `Err(())?`, a `match` whose arms all diverge) is `()` before edition 2024
// and `!` in 2024.
//@ editions: 2021 2024
use std::any::type_name;

fn name_of<T>(_: &T) -> &'static str {
    type_name::<T>()
}

fn ret_of<R>(_: impl FnOnce() -> R) -> &'static str {
    type_name::<R>()
}

fn try_out() -> Result<u8, ()> {
    if false {
        let x = Err(())?;
        println!("never here {}", name_of(&x));
    }
    Ok(3)
}

fn main() {
    println!("closure returns {}", ret_of(|| panic!()));
    println!("closure returns {}", ret_of(|| -> u8 { panic!() }));
    println!("closure returns {}", ret_of(|| loop {}));
    let n: u32 = 7;
    if n == 0 {
        let v = match n {
            0 => panic!("zero"),
            _ => return,
        };
        println!("{}", name_of(&v));
    }
    println!("{:?}", try_out());
    let f = || {
        if n > 100 {
            return 5u8;
        }
        5
    };
    println!("{}", f());
}
