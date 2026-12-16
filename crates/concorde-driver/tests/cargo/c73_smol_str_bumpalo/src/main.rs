use bumpalo::Bump;
use bumpalo::collections::{String as BumpString, Vec as BumpVec};
use smol_str::{SmolStr, ToSmolStr, format_smolstr};

fn main() {
    let s1 = SmolStr::new_inline("inline_short");
    let s2 = SmolStr::new("a_much_longer_heap_allocated_identifier_name");
    let s3 = format_smolstr!("{}:{}", s1, 42);
    let s4 = 123456u32.to_smolstr();
    println!("smol: inline={} heap={} fmt={} num={}", s1.is_heap_allocated(), s2.is_heap_allocated(), s3, s4);

    let mut arena = Bump::new();
    {
        let mut nums = BumpVec::new_in(&arena);
        for i in 0..100u32 {
            nums.push(i * i);
        }
        let mut text = BumpString::from_str_in("bump:", &arena);
        for &n in &nums[..6] {
            use std::fmt::Write;
            let _ = write!(text, "{n},");
        }
        let sum: u32 = nums.iter().sum();
        println!("arena: sum={sum} text={text} allocated>0={}", arena.allocated_bytes() > 0);
    }
    arena.reset();
    let v = arena.alloc([10u64, 20, 30, 40]);
    println!("after_reset={v:?}");
}
