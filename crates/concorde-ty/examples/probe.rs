//! Loads std crates, resolves and lowers their headers, prints counts and timings.
//! `cargo run --release -p concorde-ty --example probe -- [crate names..]` (default: core).
use concorde_ty::harness::{STD_CRATES, World};
use std::time::Instant;

fn main() {
    let names: Vec<String> = std::env::args().skip(1).collect();
    let names: Vec<&str> = if names.is_empty() { vec!["core"] } else { names.iter().map(String::as_str).collect() };
    let names: Vec<&str> = if names == ["all"] { STD_CRATES.to_vec() } else { names };
    let t = Instant::now();
    let w = World::std(&names).unwrap();
    println!("loaded+resolved {} nodes in {:.0} ms", w.corpus.parsed.ast.n_nodes, t.elapsed().as_secs_f64() * 1e3);
    for run in 0..3 {
        let t = Instant::now();
        let l = w.lower().unwrap();
        let st = l.status.as_slice();
        println!(
            "run {run}: {:.2} ms wall; nw {} np {} no {} kids {} sources {} rows {} impls {} types {} pool {}; status {:?}; unset {}; gpu {:?} encode {:.2} rounds {} retries {}",
            t.elapsed().as_secs_f64() * 1e3,
            l.nw(),
            l.cp.as_slice()[0],
            l.co.as_slice()[0],
            l.ck.as_slice()[0],
            l.cs.as_slice()[0],
            l.crows.as_slice()[0],
            l.index.n_impls.as_slice()[0],
            l.interner.n_types(),
            l.interner.pool_words(),
            &st[..2],
            st[1],
            l.stats.gpu_ms,
            l.stats.encode_ms,
            l.stats.rounds,
            l.stats.retries
        );
    }
}
