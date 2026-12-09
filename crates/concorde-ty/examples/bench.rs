//! Times T1 + T2 on the whole std graph: warm, and with the GPU idle for 300 ms before each run.
//! `cargo run --release -p concorde-ty --example bench`
use concorde_ty::harness::World;
use std::time::{Duration, Instant};

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() {
    let w = World::std_all().unwrap();
    let n = w.corpus.parsed.ast.n_nodes;
    let _ = w.lower().unwrap(); // first run: builds pipelines (shader cache warm)
    let run = |idle: u64| {
        let (mut wall, mut gpu, mut enc) = (vec![], vec![], vec![]);
        for _ in 0..15 {
            if idle > 0 {
                std::thread::sleep(Duration::from_millis(idle));
            }
            let t = Instant::now();
            let l = w.lower().unwrap();
            wall.push(t.elapsed().as_secs_f64() * 1e3);
            gpu.push(l.stats.gpu_ms.iter().sum::<f64>());
            enc.push(l.stats.encode_ms);
        }
        (median(wall), median(gpu), median(enc))
    };
    let (wall, gpu, enc) = run(0);
    println!("std graph, {n} arena nodes, warm:      wall {wall:.2} ms  (gpu {gpu:.2} ms, encode {enc:.2} ms)");
    let (wall, gpu, enc) = run(300);
    println!("std graph, GPU idle 300 ms before:  wall {wall:.2} ms  (gpu {gpu:.2} ms, encode {enc:.2} ms)");
    let l = w.lower().unwrap();
    println!(
        "{} W nodes, {} types, {} list words, {} predicate rows, {} impls; {} rounds in {} command buffer(s)",
        l.nw(),
        l.interner.n_types(),
        l.interner.pool_words(),
        l.crows.as_slice()[0],
        l.index.n_impls.as_slice()[0],
        l.stats.rounds,
        l.stats.gpu_ms.len()
    );
}
