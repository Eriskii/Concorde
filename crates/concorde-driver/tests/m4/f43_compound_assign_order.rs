// Operand order of compound assignments: a builtin one (scalars as the checker saw them) runs the right operand first,
// an overloaded one (`AddAssign::add_assign`, also for a generic `T` instantiated with `i32`) borrows the left place
// first. The generic instance took the builtin path and the overloaded one ran the right operand first.
use std::ops::AddAssign;

struct Wrapper<T>(T);

fn order<T: AddAssign + Default>(log: &mut Vec<&'static str>) {
    let mut w: Wrapper<T> = Wrapper(T::default());
    {
        log.push("lhs");
        &mut w
    }
    .0 += {
        log.push("rhs");
        T::default()
    };
}

struct Custom;

impl AddAssign<u8> for Custom {
    fn add_assign(&mut self, _: u8) {}
}

fn main() {
    let mut log = vec![];
    let mut int = Wrapper(0);
    {
        log.push("lhs");
        &mut int
    }
    .0 += {
        log.push("rhs");
        1
    };
    println!("primitive {log:?}");
    let mut log = vec![];
    order::<i32>(&mut log);
    println!("generic i32 {log:?}");
    let mut log = vec![];
    let mut c = Wrapper(Custom);
    {
        log.push("lhs");
        &mut c
    }
    .0 += {
        log.push("rhs");
        1
    };
    println!("custom {log:?}");
    let mut v = vec![1u64, 2];
    let mut i = 0;
    v[{
        i += 1;
        i
    }] += {
        i *= 10;
        i as u64
    };
    println!("{v:?} {i}");
}
