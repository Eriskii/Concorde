//! The CPU solver (`flow::solve`, the default path) and the kernel's twin (`gpu::twin`) reach the same fixed point on
//! synthetic problems (CPU only).

use concorde_borrowck::flow::{self, Problem};
use concorde_borrowck::gpu::{self, Batch};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
}

#[test]
fn solver_equals_twin() {
    let mut r = Rng(7);
    for round in 0..400 {
        let nb = 1 + r.below(60) as usize;
        let w = 1 + r.below(3) as usize;
        let mut adj: Vec<Vec<u32>> = vec![vec![]; nb];
        for b in 1..nb {
            adj[b].push((b - 1) as u32);
            if r.below(3) == 0 {
                adj[b].push(r.below(nb as u64) as u32);
            }
        }
        let mut off = vec![0u32];
        let mut flat = vec![];
        for a in &mut adj {
            a.sort();
            a.dedup();
            flat.extend(a.iter().copied());
            off.push(flat.len() as u32);
        }
        let gen_: Vec<u64> = (0..nb * w).map(|_| if r.below(3) == 0 { r.next() } else { 0 }).collect();
        let kill: Vec<u64> = (0..nb * w).map(|_| if r.below(2) == 0 { r.next() } else { 0 }).collect();
        let backward = round % 2 == 1;
        let reach = vec![true; nb];
        let p = Problem { nb, words: w, off: &off, adj: &flat, gen_: &gen_, kill: &kill, reach: &reach, backward };
        let (mut inb, mut outb) = (vec![], vec![]);
        flow::solve(&p, &mut inb, &mut outb).expect("within fuel");
        let mut b = Batch::default();
        b.add(nb, &off, &flat, w, &gen_, &kill, backward).unwrap();
        let items = b.items();
        let (out, status) = gpu::twin(&b, &items, gpu::PASS_CAP);
        assert!(status.iter().all(|&s| s != gpu::FUEL));
        assert_eq!(out, outb, "round {round}");
    }
}
