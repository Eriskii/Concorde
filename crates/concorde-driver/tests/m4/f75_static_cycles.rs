// Statics that point at each other (lower7): their initializers take each other's addresses only, so they are
// evaluated at compile time (a static is read only when the evaluation reads it), and statics whose values read other
// statics.

use std::sync::atomic::{AtomicUsize, Ordering};

struct Node {
    name: &'static str,
    next: &'static Node,
}

static A: Node = Node { name: "a", next: &B };
static B: Node = Node { name: "b", next: &C };
static C: Node = Node { name: "c", next: &A };

static SELF_REF: Node = Node { name: "self", next: &SELF_REF };

struct Table {
    entries: &'static [&'static Table],
    id: u32,
}

static T1: Table = Table { entries: &[&T2, &T3], id: 1 };
static T2: Table = Table { entries: &[&T1], id: 2 };
static T3: Table = Table { entries: &[], id: 3 };

// Values read from other statics.
static N: u32 = 40;
static M: u32 = N + 2;
static PAIR: (u32, &'static u32) = (M * 2, &N);
static NAMES: [&str; 2] = [A.name, C.next.name];

static COUNTER: AtomicUsize = AtomicUsize::new(5);
static COUNTER_REF: &AtomicUsize = &COUNTER;

fn walk(start: &'static Node, steps: usize) -> String {
    let mut out = String::new();
    let mut n = start;
    for _ in 0..steps {
        out.push_str(n.name);
        n = n.next;
    }
    out
}

fn main() {
    println!("{}", walk(&A, 7));
    println!("{}", std::ptr::eq(C.next, &A));
    println!("{} {}", SELF_REF.name, std::ptr::eq(SELF_REF.next, &SELF_REF));
    let ids: Vec<u32> = T1.entries.iter().map(|t| t.id).collect();
    println!("{:?} {} {}", ids, T2.entries[0].entries.len(), std::ptr::eq(T2.entries[0], &T1));
    println!("{} {} {:?} {:?}", N, M, (PAIR.0, *PAIR.1), NAMES);
    COUNTER_REF.fetch_add(3, Ordering::SeqCst);
    println!("{}", COUNTER.load(Ordering::SeqCst));
}
