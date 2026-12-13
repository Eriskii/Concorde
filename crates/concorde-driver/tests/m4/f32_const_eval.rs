// Consts are evaluated at compile time, as rustc does: `const_eval_select` takes its const arm, the const heap
// (`const_allocate`, `const_make_global`) gives a value that points at static data, `ptr_guaranteed_cmp` answers
// "unknown" for pointers whose equality is only known at run time, `f16` consts evaluate, and a const's value that
// holds pointers (to strings, other consts' data, functions, statics, vtables) is placed as data.
#![feature(core_intrinsics, const_eval_select, const_heap, const_raw_ptr_comparison, f16)]
#![allow(internal_features)]

use std::fmt::Debug;
use std::intrinsics::{const_allocate, const_deallocate, const_eval_select, const_make_global};

const fn yes() -> bool {
    true
}

fn no() -> bool {
    false
}

const fn is_const_eval() -> bool {
    const_eval_select((), yes, no)
}

const IN_CONST: bool = is_const_eval();

const fn heap_int(v: i32) -> &'static i32 {
    unsafe {
        let p = const_allocate(4, 4) as *mut i32;
        *p = v;
        &*(const_make_global(p as *mut u8) as *const i32)
    }
}

const HEAP: &i32 = heap_int(20);
const HEAP_RAW: *const i32 = heap_int(21);

const TRANSIENT: i32 = unsafe {
    let p = const_allocate(8, 8) as *mut i64;
    *p = 7;
    let v = *p as i32;
    const_deallocate(p as *mut u8, 8, 8);
    v * 6
};

// A heap allocation holding pointers into other memory: a string and another allocation.
struct Node {
    name: &'static str,
    next: Option<&'static Node>,
}

const fn node(name: &'static str, next: Option<&'static Node>) -> &'static Node {
    unsafe {
        let p = const_allocate(std::mem::size_of::<Node>(), std::mem::align_of::<Node>()) as *mut Node;
        p.write(Node { name, next });
        &*(const_make_global(p as *mut u8) as *const Node)
    }
}

const LIST: &Node = node("a", Some(node("b", Some(node("c", None)))));

const EMPTY_SLICE: &[i32] = &[];
const EMPTY_EQ: Option<bool> = EMPTY_SLICE.as_ptr().guaranteed_eq(&[] as *const _);
const NULL_EQ: Option<bool> = EMPTY_SLICE.as_ptr().guaranteed_eq(std::ptr::null());

static TARGET: u64 = 99;
const TO_STATIC: &u64 = &TARGET;

const WORDS: &[&str] = &["one", "two", "three"];
const FNS: [fn(i32) -> i32; 2] = [double, |x| x + 1];
const DYN: &dyn Debug = &(1u8, "two");

fn double(x: i32) -> i32 {
    x * 2
}

const HALF: f16 = 1.5;
const NEG_INF: f16 = f16::NEG_INFINITY;

fn classify(x: f16) -> &'static str {
    match x {
        NEG_INF => "neg inf",
        f16::NEG_INFINITY..0.0 => "negative",
        _ => "other",
    }
}

fn main() {
    let at_run_time = is_const_eval();
    println!("{IN_CONST} {at_run_time}");
    println!("{} {} {TRANSIENT}", *HEAP, unsafe { *HEAP_RAW });
    let mut n = Some(LIST);
    while let Some(x) = n {
        print!("{} ", x.name);
        n = x.next;
    }
    println!();
    println!("{EMPTY_EQ:?} {NULL_EQ:?}");
    println!("{} {}", *TO_STATIC, std::ptr::eq(TO_STATIC, &TARGET));
    println!("{WORDS:?} {} {}", FNS[0](4), FNS[1](4));
    println!("{DYN:?}");
    println!("{} {} {}", HALF as f32, classify(NEG_INF), classify(-HALF));
    // Every use of a const has its own copy.
    let mut a = WORDS;
    a = &a[1..];
    println!("{a:?} {WORDS:?}");
}
