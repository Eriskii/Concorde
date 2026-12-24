//! Allocation, collections, sorting, dispatch: what most real Rust programs spend their time in.
#[path = "harness.rs"]
mod harness;
use harness::{Rng, Suite};
use std::collections::{BTreeMap, BinaryHeap, HashMap, VecDeque};
use std::fmt::Write;
use std::hint::black_box as bb;
use std::rc::Rc;

struct Tree(Option<Box<(Tree, Tree)>>);
fn tree(d: u32) -> Tree { if d == 0 { Tree(None) } else { Tree(Some(Box::new((tree(d - 1), tree(d - 1))))) } }
fn count(t: &Tree) -> u64 { match &t.0 { None => 1, Some(b) => 1 + count(&b.0) + count(&b.1) } }

#[derive(Clone, Copy)]
enum Op { Push(i64), Add, Mul, Dup, Swap, Pop, JmpNz(usize), Dec, Halt }
#[inline(never)]
fn vm(code: &[Op]) -> i64 {
    let (mut st, mut pc, mut acc): (Vec<i64>, usize, i64) = (Vec::with_capacity(16), 0, 0);
    loop {
        match code[pc] {
            Op::Push(x) => st.push(x),
            Op::Add => { let b = st.pop().unwrap(); let a = st.pop().unwrap(); st.push(a.wrapping_add(b)); }
            Op::Mul => { let b = st.pop().unwrap(); let a = st.pop().unwrap(); st.push(a.wrapping_mul(b)); }
            Op::Dup => { let a = *st.last().unwrap(); st.push(a); }
            Op::Swap => { let n = st.len(); st.swap(n - 1, n - 2); }
            Op::Pop => acc = acc.rotate_left(1) ^ st.pop().unwrap(),
            Op::Dec => *st.last_mut().unwrap() -= 1,
            Op::JmpNz(t) => if *st.last().unwrap() != 0 { pc = t; continue; },
            Op::Halt => return acc,
        }
        pc += 1;
    }
}
trait Shape { fn area(&self) -> f64; fn scale(&mut self, k: f64); }
struct Sq(f64); struct Circ(f64); struct Tri(f64, f64);
impl Shape for Sq { fn area(&self) -> f64 { self.0 * self.0 } fn scale(&mut self, k: f64) { self.0 *= k; } }
impl Shape for Circ { fn area(&self) -> f64 { self.0 * self.0 * 3.14159 } fn scale(&mut self, k: f64) { self.0 *= k; } }
impl Shape for Tri { fn area(&self) -> f64 { self.0 * self.1 * 0.5 } fn scale(&mut self, k: f64) { self.0 *= k; self.1 *= k; } }

#[derive(Clone, Debug, PartialEq)]
enum Json { Null, Bool(bool), Num(f64), Str(String), Arr(Vec<Json>), Obj(Vec<(String, Json)>) }
struct P<'a> { b: &'a [u8], i: usize }
impl P<'_> {
    fn ws(&mut self) { while matches!(self.b.get(self.i), Some(b' ' | b'\n')) { self.i += 1; } }
    fn val(&mut self) -> Result<Json, String> {
        self.ws();
        let v = match self.b.get(self.i).copied() {
            Some(b'n') => { self.i += 4; Json::Null }
            Some(b't') => { self.i += 4; Json::Bool(true) }
            Some(b'f') => { self.i += 5; Json::Bool(false) }
            Some(b'"') => Json::Str(self.string()?),
            Some(b'[') => { self.i += 1; let mut v = vec![]; loop { self.ws(); if self.b[self.i] == b']' { self.i += 1; break; } v.push(self.val()?); self.ws(); if self.b[self.i] == b',' { self.i += 1; } } Json::Arr(v) }
            Some(b'{') => { self.i += 1; let mut v = vec![]; loop { self.ws(); if self.b[self.i] == b'}' { self.i += 1; break; } let k = self.string()?; self.ws(); if self.b[self.i] != b':' { return Err(format!("expected : at {}", self.i)); } self.i += 1; v.push((k, self.val()?)); self.ws(); if self.b[self.i] == b',' { self.i += 1; } } Json::Obj(v) }
            Some(b'-' | b'0'..=b'9') => { let s = self.i; while matches!(self.b.get(self.i), Some(b'-' | b'.' | b'e' | b'0'..=b'9')) { self.i += 1; } Json::Num(std::str::from_utf8(&self.b[s..self.i]).unwrap().parse().map_err(|_| "num".to_string())?) }
            c => return Err(format!("unexpected {c:?}")),
        };
        Ok(v)
    }
    fn string(&mut self) -> Result<String, String> {
        self.i += 1;
        let s = self.i;
        while *self.b.get(self.i).ok_or("eof")? != b'"' { self.i += 1; }
        self.i += 1;
        Ok(String::from_utf8_lossy(&self.b[s..self.i - 1]).into_owned())
    }
}
fn weigh(j: &Json) -> u64 { match j { Json::Null => 1, Json::Bool(b) => 2 + *b as u64, Json::Num(n) => n.to_bits() >> 40, Json::Str(s) => s.len() as u64, Json::Arr(v) => v.iter().map(weigh).sum(), Json::Obj(v) => v.iter().map(|(k, v)| k.len() as u64 + weigh(v)).sum() } }

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Rec { key: u32, name: String, tag: Option<u16> }
struct Node { val: u64, next: Vec<Rc<Node>> }
fn walk(n: &Rc<Node>) -> u64 { n.next.iter().map(|c| walk(&Rc::clone(c))).fold(n.val, |a, x| a.rotate_left(1) ^ x) }

fn main() {
    let s = Suite::new();
    let mut r = Rng(0xA0761D6478BD642F);
    let xs: Vec<u64> = (0..8192).map(|_| r.next()).collect();
    let recs: Vec<Rec> = (0..1024).map(|_| { let x = r.next(); Rec { key: (x % 300) as u32, name: format!("n{}", x % 1009), tag: (x & 8 == 0).then_some(x as u16) } }).collect();
    let words: Vec<String> = (0..4096).map(|_| format!("w{}", r.next() % 700)).collect();
    s.run("binary_trees", || count(&tree(bb(12))));
    s.run("sort_u64", || { let mut v = xs.clone(); v.sort_unstable(); v[100] });
    s.run("sort_stable_rec", || { let mut v = recs.clone(); v.sort(); v[500].key as u64 });
    s.run("sort_by_key", || { let mut v = xs.clone(); v.sort_by_key(|x| x.rotate_left(20)); v[7] });
    s.run("hashmap_u64", || { let mut m = HashMap::new(); for x in bb(&xs) { *m.entry(x % 2048).or_insert(0u64) += x >> 7; } xs.iter().filter_map(|x| m.get(&(x % 4096))).fold(0, |a, x| a ^ x) });
    s.run("hashmap_string", || { let mut m: HashMap<&str, u32> = HashMap::new(); for w in bb(&words) { *m.entry(w).or_default() += 1; } m.values().map(|x| (*x as u64).pow(2)).sum() });
    s.run("btreemap", || { let mut m = BTreeMap::new(); for x in bb(&xs) { m.insert(x % 5000, *x); } m.range(1000..3000).fold(0, |a, (k, v)| a ^ k ^ v) });
    s.run("binary_heap", || { let mut h = BinaryHeap::new(); let mut a = 0u64; for x in bb(&xs) { h.push(*x); if h.len() > 256 { a ^= h.pop().unwrap(); } } a });
    s.run("vecdeque_bfs", || { let n = 4096usize; let mut d = vec![u32::MAX; n]; let mut q = VecDeque::from([0usize]); d[0] = 0; while let Some(u) = q.pop_front() { for k in 0..3 { let v = (u * 3 + xs[(u + k) % 8192] as usize) % n; if d[v] == u32::MAX { d[v] = d[u] + 1; q.push_back(v); } } } d.iter().map(|x| *x as u64).sum() });
    s.run("vec_push", || { let mut v = Vec::new(); for x in bb(&xs) { v.push((*x, *x as u32)); } v.iter().map(|x| x.0 ^ x.1 as u64).fold(0, |a, b| a ^ b) });
    s.run("fmt_write", || { let mut o = String::new(); for x in &bb(&xs)[..1024] { write!(o, "{}:{:x} ", x % 1000, x >> 40).unwrap(); } o.len() as u64 });
    let code = [Op::Push(5000), Op::Dup, Op::Push(7), Op::Mul, Op::Push(13), Op::Add, Op::Pop, Op::Push(3), Op::Swap, Op::Dec, Op::Swap, Op::Pop, Op::JmpNz(1), Op::Halt];
    s.run("bytecode_vm", || vm(bb(&code)) as u64);
    let mut shapes: Vec<Box<dyn Shape>> = xs[..4096].iter().map(|x| { let f = (x % 100) as f64; match x % 3 { 0 => Box::new(Sq(f)) as Box<dyn Shape>, 1 => Box::new(Circ(f)), _ => Box::new(Tri(f, f + 1.0)) } }).collect();
    s.run("dyn_dispatch", || { let mut a = 0.0; for x in bb(&mut shapes).iter_mut() { x.scale(-1.0); a += x.area(); } a.to_bits() });
    let mut doc = String::from("[");
    for x in &xs[..400] { write!(doc, "{{\"id\": {}, \"name\": \"user{}\", \"ok\": {}, \"tags\": [\"a\", \"bc\", null], \"score\": {}.5}}, ", x % 10000, x % 77, x & 1 == 0, x % 100).unwrap(); }
    doc.push(']');
    s.run("json_parse", || weigh(&P { b: bb(doc.as_bytes()), i: 0 }.val().unwrap()));
    let leaves: Vec<_> = (0..64u64).map(|v| Rc::new(Node { val: v * 77, next: vec![] })).collect();
    let mids: Vec<_> = (0..64usize).map(|i| Rc::new(Node { val: i as u64, next: (0..8).map(|k| leaves[(i * 5 + k) % 64].clone()).collect() })).collect();
    let root = Rc::new(Node { val: 1, next: mids });
    s.run("rc_graph", || walk(bb(&root)));
    s.run("iter_chain", || bb(&xs).chunks(4).enumerate().filter(|(i, _)| i % 3 != 0).flat_map(|(i, c)| c.iter().map(move |x| x ^ i as u64)).skip(5).step_by(3).fold(0u64, |a, x| a.wrapping_add(x)));
}
