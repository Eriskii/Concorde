//! Every probe kernel against its CPU twin, on tiny inputs (rule 0). Run serially:
//! `cargo test --release -p concorde-silicon --test gpu -- --test-threads=1`. Each test refuses to start while the GPU
//! tripwire is set.

use concorde_mk::rig::Mem;
use concorde_silicon::gpu::{self, blit, mem, rt};
use concorde_silicon::stddata::Node;

#[test]
fn memory_kernels_equal_their_twins() {
    let r = gpu::rig().unwrap();
    let ring = mem::ring(1 << 16);
    let buf = gpu::upload(&r, &ring).unwrap();
    for steps in [1, 17, 1000] {
        let (_, last) = mem::chase(&r, &buf, steps).unwrap();
        assert_eq!(last, mem::chase_twin(&ring, 0, steps));
    }
    let mask = (ring.len() / 4 - 1) as u32;
    let (_, got) = mem::read(&r, &buf, mask, 512, 9).unwrap();
    for tid in 0..512 {
        assert_eq!(got[tid as usize], mem::read_twin(&ring, mask, 9, tid, 512));
    }
    let table_v: Vec<u32> = (0..1u32 << 14).map(|i| i.wrapping_mul(0x9E37_79B9)).collect();
    let table = gpu::upload(&r, &table_v).unwrap();
    for path in mem::Path::ALL {
        let tex = mem::texture_view(&table, table_v.len(), path).unwrap();
        for stream in [0, 1] {
            let p =
                mem::GatherP { mask: (1 << 14) - 1, iters: 13, smask: mask, stream, width_log2: mem::TEX_WIDTH_LOG2 };
            let (_, got) = mem::gather(&r, path, &table, tex.as_deref(), &buf, p, 256).unwrap();
            for tid in 0..256 {
                assert_eq!(got[tid as usize], mem::gather_twin(&table_v, &ring, &p, tid, 256), "{path:?} {stream}");
            }
        }
    }
    gpu::check_tripwire().unwrap();
}

#[test]
fn blit_and_compute_copies_and_fills_are_exact() {
    let r = gpu::rig().unwrap();
    let n = 1usize << 14;
    let src_v: Vec<u32> = (0..n as u32).map(|i| i ^ 0xdead_beef).collect();
    let src = gpu::upload(&r, &src_v).unwrap();
    let dst = r.buffer(Mem::Shared, n).unwrap();
    for bytes in [16usize, 4096 + 16, n * 4] {
        let words = bytes / 4;
        let cmd = r.command_buffer().unwrap();
        blit::encode_fill(&cmd, &dst, n * 4, 0).unwrap();
        blit::encode_copy(&cmd, &src, &dst, bytes).unwrap();
        gpu::run(&cmd, "sil_test_blit").unwrap();
        assert_eq!(&dst.as_slice()[..words], &src_v[..words]);
        assert!(dst.as_slice()[words..].iter().all(|&w| w == 0));
        let cmd = r.command_buffer().unwrap();
        blit::encode_compute(&r, &cmd, None, &dst, n * 4).unwrap();
        blit::encode_compute(&r, &cmd, Some(&src), &dst, bytes).unwrap();
        gpu::run(&cmd, "sil_test_compute").unwrap();
        assert_eq!(&dst.as_slice()[..words], &src_v[..words]);
        assert!(dst.as_slice()[words..].iter().all(|&w| w == 0x5a5a_5a5a));
    }
    gpu::check_tripwire().unwrap();
}

/// Nested intervals (three levels, siblings disjoint, one crossing a row of the plane) and queries everywhere: the ray
/// queries and the binary-search kernel equal the twin, and the twin equals a scan.
#[test]
fn ray_queries_equal_the_twin() {
    let mut r = gpu::rig().unwrap();
    rt::load(&mut r).unwrap();
    let row = 1u32 << rt::ROW_BITS;
    let mut nodes = vec![];
    for f in 0..3u32 {
        let base = [0, 1000, row - 500][f as usize];
        nodes.push(Node { lo: base, hi: base + 900, depth: 0 });
        for c in 0..4u32 {
            let lo = base + 10 + c * 200;
            nodes.push(Node { lo, hi: lo + 150, depth: 1 });
            nodes.push(Node { lo: lo + 20, hi: lo + 30, depth: 2 });
        }
    }
    nodes.sort_by_key(|n| (n.lo, n.depth));
    let iv = rt::Intervals::from_nodes(&nodes);
    let q: Vec<u32> = (0..4000u32).map(|i| i * 3).chain((0..2000u32).map(|i| row - 1600 + i)).collect();
    let climb = iv.max_depth() + 2;
    let want: Vec<u32> = q.iter().map(|&x| rt::stab_twin(&iv, x, climb)).collect();
    for (&x, &w) in q.iter().zip(&want) {
        assert_eq!(w, rt::stab_scan(&iv, x), "twin != scan at {x}");
    }
    let chunks = rt::row_chunks(&iv).unwrap();
    assert_eq!(chunks.len(), 1);
    let g = rt::geometry_rows(&iv, chunks[0].0, chunks[0].1);
    let (accel, _, _) = rt::build(&r, &g).unwrap();
    let prim = gpu::upload(&r, &g.prim_node).unwrap();
    let qb = gpu::upload(&r, &q).unwrap();
    let (_, got) = rt::rt_query(&r, &accel, &prim, &qb, q.len(), false).unwrap();
    assert_eq!(got, want);
    let cols =
        [gpu::upload(&r, &iv.lo).unwrap(), gpu::upload(&r, &iv.hi).unwrap(), gpu::upload(&r, &iv.parent).unwrap()];
    let (_, got) = rt::bs_query(&r, [&cols[0], &cols[1], &cols[2]], iv.len(), climb, &qb, q.len()).unwrap();
    assert_eq!(got, want);
    gpu::check_tripwire().unwrap();
}
