//! The ray-tracing units as a point-location engine (docs/SILICON.md, unit 2), on the std graph's real header nodes:
//! for every identifier occurrence, the deepest header node that contains it; and, as a sorted-key lookup, every
//! occurrence's text-key hash looked up among the distinct symbols' hashes. Ray queries against the same answer by
//! binary search on the GPU and on the CPU (1 and 16 threads); every GPU answer is checked against the CPU twin.
//!
//! `CONCORDE_GPU_MAX_MS=100 cargo run --release -p concorde-silicon --example silicon_rt -- tiny` first.

use std::time::Instant;

use concorde_silicon::gpu::{self, rt};
use concorde_silicon::hash::base;
use concorde_silicon::stddata::{self, Node};

/// Rays per command buffer: `RAYS_PER_MS` x 2.5 ms of worst case.
const BATCH: usize = 1 << 18;

fn cpu_all(iv: &rt::Intervals, q: &[u32], climb: u32, threads: usize) -> (f64, Vec<u32>) {
    let t = Instant::now();
    let mut out = vec![0u32; q.len()];
    let per = q.len().div_ceil(threads);
    std::thread::scope(|s| {
        for (o, c) in out.chunks_mut(per).zip(q.chunks(per)) {
            s.spawn(move || {
                for (d, &x) in o.iter_mut().zip(c) {
                    *d = rt::stab_twin(iv, x, climb);
                }
            });
        }
    });
    (t.elapsed().as_secs_f64() * 1e3, out)
}

fn run_case(r: &concorde_mk::rig::Rig, name: &str, iv: &rt::Intervals, q: &[u32], any: bool) -> Result<(), String> {
    let climb = iv.max_depth() + 2;
    println!("\n{name}: {} intervals (max depth {}), {} queries", iv.len(), iv.max_depth(), q.len());
    // One acceleration structure per run of rows of at most `MAX_TRIS` triangles (each build's worst case under the
    // target); a query goes to the structure of its row.
    let chunks = rt::row_chunks(iv)?;
    let (mut geo_ms, mut build_ns, mut size, mut tris) = (0f64, 0u64, 0usize, 0usize);
    let mut built = vec![];
    for &(a, b) in &chunks {
        let t = Instant::now();
        let g = rt::geometry_rows(iv, a, b);
        geo_ms += t.elapsed().as_secs_f64() * 1e3;
        let (accel, ns, sz) = rt::build(r, &g)?;
        build_ns += ns;
        size += sz;
        tris += g.prim_node.len();
        built.push((accel, gpu::upload(r, &g.prim_node)?));
    }
    println!(
        "  BVH: {tris} triangles in {} structures, geometry made on the CPU in {geo_ms:.1} ms, built in {:.2} ms of GPU, {:.1} MB",
        chunks.len(),
        build_ns as f64 / 1e6,
        size as f64 / 1e6
    );
    let chunk_of = |x: u32| chunks.iter().position(|&(a, b)| (a..b).contains(&(x >> rt::ROW_BITS))).unwrap_or(0);
    let mut by_chunk: Vec<Vec<usize>> = vec![vec![]; chunks.len()];
    for (i, &x) in q.iter().enumerate() {
        by_chunk[chunk_of(x)].push(i);
    }
    let cols = [gpu::upload(r, &iv.lo)?, gpu::upload(r, &iv.hi)?, gpu::upload(r, &iv.parent)?];
    let (cpu1, want) = cpu_all(iv, q, climb, 1);
    let (cpu16, want16) = cpu_all(iv, q, climb, 16);
    assert_eq!(want, want16);
    assert!(!want.contains(&(u32::MAX - 1)), "the CPU twin's climb ran out");
    for &i in q.iter().step_by((q.len() / 50).max(1)) {
        assert_eq!(rt::stab_twin(iv, i, climb), rt::stab_scan(iv, i), "twin != scan at {i}");
    }
    let (mut rt_best, mut bs_best) = (u64::MAX, u64::MAX);
    for rep in 0..3 {
        let mut a = 0u64;
        let mut got_rt = vec![u32::MAX - 2; q.len()];
        for (c, idx) in by_chunk.iter().enumerate() {
            for part in idx.chunks(BATCH) {
                let qs: Vec<u32> = part.iter().map(|&i| q[i]).collect();
                let qb = gpu::upload(r, &qs)?;
                let (ns, got) = rt::rt_query(r, &built[c].0, &built[c].1, &qb, qs.len(), any)?;
                a += ns;
                for (&i, g) in part.iter().zip(got) {
                    got_rt[i] = g;
                }
            }
        }
        let mut b = 0u64;
        let mut got_bs = Vec::with_capacity(q.len());
        for chunk in q.chunks(BATCH) {
            let qb = gpu::upload(r, chunk)?;
            let (ns, got) = rt::bs_query(r, [&cols[0], &cols[1], &cols[2]], iv.len(), climb, &qb, chunk.len())?;
            b += ns;
            got_bs.extend(got);
        }
        if rep == 0 {
            assert_eq!(got_bs, want, "binary-search kernel != twin");
            let bad = got_rt.iter().zip(&want).filter(|(x, y)| x != y).count();
            assert_eq!(bad, 0, "ray queries != twin in {bad} of {}", q.len());
        }
        rt_best = rt_best.min(a);
        bs_best = bs_best.min(b);
    }
    let per_us = |ns: u64| q.len() as f64 / (ns as f64 / 1e3);
    println!(
        "  ray queries {:.2} ms GPU ({:.0} per us) | GPU binary search {:.2} ms ({:.0} per us) | CPU 1 thread {cpu1:.2} ms, 16 threads {cpu16:.2} ms",
        rt_best as f64 / 1e6,
        per_us(rt_best),
        bs_best as f64 / 1e6,
        per_us(bs_best)
    );
    println!("  every answer equal to the CPU twin's");
    Ok(())
}

fn main() -> Result<(), String> {
    let tiny = std::env::args().any(|a| a == "tiny");
    let d = stddata::load(12)?;
    let mut r = gpu::rig()?;
    rt::load(&mut r)?;

    // Header nodes; the queries: every identifier occurrence's start offset.
    let (nodes, occ): (Vec<Node>, Vec<u32>) = if tiny {
        let nodes: Vec<Node> = d.nodes.iter().take(1000).copied().collect();
        let end = nodes.iter().map(|n| n.hi).max().unwrap_or(0);
        (nodes, d.idents.iter().map(|o| o.0).filter(|&x| x < end).take(1000).collect())
    } else {
        (d.nodes.clone(), d.idents.iter().map(|o| o.0).collect())
    };
    let iv = rt::Intervals::from_nodes(&nodes);
    run_case(&r, "header nodes containing each identifier", &iv, &occ, false)?;
    if tiny {
        // Builds of growing size, to see the build's rate before the full one.
        for n in [10_000usize, 100_000] {
            let iv = rt::Intervals::from_nodes(&d.nodes[..n]);
            let g = rt::geometry(&iv);
            assert!(g.prim_node.len() <= rt::MAX_TRIS);
            let (_, ns, _) = rt::build(&r, &g)?;
            println!("  build of {} triangles: {:.2} ms GPU", g.prim_node.len(), ns as f64 / 1e6);
        }
    }

    // Sorted keys: the distinct symbols' text-key hashes as unit intervals; every occurrence's hash looked up.
    let mut keys: Vec<(u32, u32)> = d
        .symbols
        .iter()
        .enumerate()
        .map(|(i, &(lo, len))| (base::text_key(&d.src, lo as usize, len as usize), i as u32))
        .collect();
    keys.sort_unstable();
    keys.dedup_by_key(|k| k.0);
    if tiny {
        keys.truncate(1000);
    }
    let kn: Vec<Node> =
        keys.iter().map(|&(h, _)| Node { lo: h, hi: h + 1, depth: 0 }).filter(|n| n.hi > n.lo).collect();
    let kiv = rt::Intervals::from_nodes(&kn);
    let probes: Vec<u32> = d
        .idents
        .iter()
        .map(|&(lo, len)| base::text_key(&d.src, lo as usize, len as usize))
        .take(if tiny { 1000 } else { usize::MAX })
        .collect();
    run_case(
        &r,
        "symbol hashes (sorted keys) looked up by every occurrence's hash, closest hit",
        &kiv,
        &probes,
        false,
    )?;
    run_case(&r, "the same, any hit", &kiv, &probes, true)?;
    gpu::check_tripwire()?;
    Ok(())
}
