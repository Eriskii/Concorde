//! `bk_rr` against its twin (`gpu::twin`) on synthetic problems: forward and backward, chains, loops, diamonds,
//! several words, problems at the caps. Run serially, first at `CONCORDE_GPU_MAX_MS=100`.

use concorde_borrowck::gpu::{self, Batch};

/// A small deterministic generator (no dependency).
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

/// A random problem of `nb` blocks: a chain with forward jumps and loops back, `w` words.
fn problem(r: &mut Rng, nb: usize, w: usize) -> (Vec<u32>, Vec<u32>, Vec<u64>, Vec<u64>) {
    let mut adj: Vec<Vec<u32>> = vec![vec![]; nb];
    for b in 1..nb {
        adj[b].push((b - 1) as u32);
        if r.below(4) == 0 {
            adj[b].push(r.below(nb as u64) as u32);
        }
    }
    let mut off = vec![0u32];
    let mut flat = vec![];
    for a in &adj {
        let mut a = a.clone();
        a.sort();
        a.dedup();
        flat.extend(a);
        off.push(flat.len() as u32);
    }
    let gen_: Vec<u64> = (0..nb * w).map(|_| if r.below(3) == 0 { r.next() & r.next() } else { 0 }).collect();
    let kill: Vec<u64> = (0..nb * w).map(|_| if r.below(2) == 0 { r.next() & r.next() } else { 0 }).collect();
    (off, flat, gen_, kill)
}

fn batch(seed: u64, n: usize, max_nb: usize) -> Batch {
    let mut r = Rng(seed);
    let mut b = Batch::default();
    for i in 0..n {
        let nb = 1 + r.below(max_nb as u64) as usize;
        let w = 1 + r.below(3) as usize;
        let (off, adj, g, k) = problem(&mut r, nb, w);
        b.add(nb, &off, &adj, w, &g, &k, i % 2 == 1).expect("within the caps");
    }
    b
}

fn compare(b: &Batch, pass_cap: u32) {
    assert!(!std::env::temp_dir().join("concorde-gpu.tripped").exists(), "tripwire set: no GPU work");
    let items = b.items();
    let (out_t, st_t) = gpu::twin(b, &items, pass_cap);
    let g = gpu::Gpu::new().expect("Metal context");
    let (out_g, st_g, ms, bufs) = g.solve(b, &items, pass_cap).expect("GPU solve");
    assert_eq!(st_g, st_t, "statuses differ");
    assert_eq!(out_g, out_t, "out words differ");
    eprintln!("{} items, {bufs} command buffers, {ms:.3} ms of GPU", items.len());
    assert!(!std::env::temp_dir().join("concorde-gpu.tripped").exists());
}

#[test]
fn gpu_equals_twin() {
    // Tiny first.
    compare(&batch(1, 4, 4), 64);
    compare(&batch(2, 300, 40), 64);
    compare(&batch(3, 50, 256), 64);
    // Out of passes on purpose: the statuses say so on both sides.
    compare(&batch(4, 40, 200), 2);
}
