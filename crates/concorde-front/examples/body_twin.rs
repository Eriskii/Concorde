//! GPU safety rule 0 for the body resolver: runs the front with every body in the arena (`Options::bodies`), then the
//! CPU twin of `res_body_count` / `res_body_paths` (`concorde_resolve::twin`) over every body leaf, and prints the
//! per-loop step maxima the fuel budgets come from, the per-body totals, the status words, and arena-wide maxima for
//! the header kernels' walks (depth, children per node, def and module chains). With `CONCORDE_FRONT_BODY_PATHS=0` no
//! body kernel runs (the first runs of a changed one).
//!
//! `cargo run --release -p concorde-front --example body_twin [-- --lazy] [--threads N] [--unresolved N] [--dump FILE]`
//! (`--unresolved N`: the N most common texts of the body paths left unresolved; `--dump FILE`: every record).

use concorde_front::{Options, run};
use concorde_resolve::consts::{NONE, slot};
use concorde_resolve::twin::{self, class};
use concorde_syntax::ast as k;
use std::time::Instant;

concorde_gpu::boot_at_start!(concorde_front::specs);

fn library() -> std::path::PathBuf {
    let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().expect("rustc");
    std::path::PathBuf::from(String::from_utf8(out.stdout).unwrap().trim()).join("lib/rustlib/src/rust/library")
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let threads = args.iter().position(|a| a == "--threads").map_or(8, |i| args[i + 1].parse().unwrap());
    let t0 = Instant::now();
    let mut o = Options::new(library());
    o.lazy = args.iter().any(|a| a == "--lazy");
    o.bodies = true;
    let f = run(&o, t0).unwrap_or_else(|e| panic!("front failed: {e}"));
    println!("{}", f.timings.report());
    let s = &f.staged;
    let n = s.n_nodes;
    let (head, parent, size) = (&s.head.as_slice()[..n], &s.parent.as_slice()[..n], &s.size.as_slice()[..n]);
    let kind = |i: usize| (head[i] & 0xFFFF) as u16;

    // Arena-wide maxima: the longest parent chain, the most children of one node, the deepest def and module chains.
    let mut depth = vec![0u32; n];
    let (mut max_depth, mut max_kids, mut kids_at) = (0u32, 0u32, 0usize);
    for i in 0..n {
        let p = parent[i];
        if p != NONE && (p as usize) < i {
            depth[i] = depth[p as usize] + 1;
        } else if p != NONE {
            let (mut d, mut q) = (0, p);
            while q != NONE && d <= n as u32 {
                d += 1;
                q = parent[q as usize];
            }
            depth[i] = d;
        }
        max_depth = max_depth.max(depth[i]);
        let (mut c, end, mut nk) = (i as u32 + 1, i as u32 + size[i], 0u32);
        while c < end {
            nk += 1;
            c += size[c as usize].max(1);
        }
        if nk > max_kids {
            max_kids = nk;
            kids_at = i;
        }
    }
    let r = &f.resolved;
    let nd = r.n(slot::DEFS);
    let d0 = &r.d0.as_slice()[..nd];
    let (mut max_defs, mut max_conts) = (0u32, 0u32);
    for d in 0..nd {
        let (mut x, mut c) = (d as u32, 0u32);
        while x != NONE && c <= nd as u32 {
            c += 1;
            x = d0[x as usize][3];
        }
        max_defs = max_defs.max(c);
    }
    let nc = r.n(slot::CONTS);
    let cinfo = &r.cinfo.as_slice()[..nc];
    for cc in 0..nc {
        let (mut x, mut c) = (cc as u32, 0u32);
        while x != NONE && c <= nc as u32 {
            c += 1;
            x = cinfo[x as usize][1];
        }
        max_conts = max_conts.max(c);
    }
    // The longest lookup there can be: a name that is nowhere, from every container, in every namespace (it
    // explores every glob reachable within the lookup's stack).
    let tab = twin::Tab::of(r);
    let absent = r.params.n_syms + 7;
    let mut lm = twin::Meter::default();
    let mut lo = 0u32;
    for c in 0..nc as u32 {
        for ns in 0..3 {
            tab.look_in(c, ns, absent, NONE, [NONE; 3], c, &mut lo, &mut lm);
        }
    }
    println!(
        "lookups of an absent name from every container: max {} steps, max module chain {}, ovf {lo}",
        lm.max[class::LOOK],
        lm.max[class::CONTS]
    );
    println!(
        "arena: {n} nodes, max depth {max_depth}, max children {max_kids} (node {kids_at}, kind {}); defs {nd}, \
         max def chain {max_defs}; containers {nc}, max module chain {max_conts}",
        kind(kids_at)
    );

    // Every parsed body leaf (`FN_BODY`, `CONST_INIT` of a fn, const or static).
    let leaves: Vec<u32> = (0..n)
        .filter(|&i| {
            matches!(kind(i), k::FN_BODY | k::CONST_INIT)
                && size[i] > 1
                && parent[i] != NONE
                && matches!(kind(parent[i] as usize), k::FN | k::CONST | k::STATIC)
        })
        .map(|i| i as u32)
        .collect();
    let biggest = leaves.iter().map(|&b| size[b as usize]).max().unwrap_or(0);
    println!("bodies: {} leaves, {} nodes in all, largest {biggest} nodes", leaves.len(), {
        leaves.iter().map(|&b| size[b as usize] as u64).sum::<u64>()
    });

    let arena = s.arena();
    let hyg = s.resolve_input().hygiene;
    let ta = twin::arena(&arena, hyg);
    // `--gpu N`: the kernels on N bodies spread over the list (all with N = 0), compared with the twin.
    if let Some(i) = args.iter().position(|a| a == "--gpu") {
        let want: usize = args[i + 1].parse().unwrap();
        let sample: Vec<u32> = if want == 0 || want >= leaves.len() {
            leaves.clone()
        } else {
            (0..want).map(|j| leaves[j * leaves.len() / want]).collect()
        };
        let t = Instant::now();
        let g = r.resolve_bodies(&f.ctx, &arena, hyg, &sample, false).unwrap_or_else(|e| panic!("GPU: {e}"));
        let gms = t.elapsed().as_secs_f64() * 1e3;
        let tw = twin::resolve_bodies(r, &ta, &sample, threads);
        let same_recs = g.recs == tw.recs && g.off == tw.off;
        let same_st = g.status == tw.status;
        let diff = g.recs.iter().zip(&tw.recs).filter(|(a, b)| a != b).count();
        println!(
            "gpu: {} bodies, {} records, gpu {:?} ms, wall {gms:.1} ms; equal to the twin: records {same_recs} ({diff} \
             differ), status {same_st}",
            sample.len(),
            g.recs.len(),
            g.gpu_ms,
        );
        if !same_recs {
            for (j, (a, b)) in g.recs.iter().zip(&tw.recs).enumerate().filter(|(_, (a, b))| a != b).take(10) {
                println!("  record {j}: gpu {a:?} twin {b:?}");
            }
        }
        return;
    }
    {
        let t = Instant::now();
        let out = twin::resolve_bodies(r, &ta, &leaves, threads);
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let mut st = [0usize; 6];
        for &x in &out.status {
            for (b, c) in st.iter_mut().enumerate() {
                if x & (1 << b) != 0 {
                    *c += 1;
                }
            }
        }
        println!(
            "twin: {:.1} ms on {threads} threads, {} records; status: locals {} blocks {} depth {} fuel {} out {} owner {} \
             (counting pass {})",
            ms,
            out.recs.len(),
            st[0],
            st[1],
            st[2],
            st[3],
            st[4],
            st[5],
            out.count_status
        );
        let mut all = twin::Meter::default();
        for m in &out.meters {
            all.merge(m);
        }
        for c in 0..class::N {
            let (bi, m) = out.meters.iter().enumerate().max_by_key(|(_, m)| m.max[c]).unwrap();
            println!(
                "  max {:>5}: {:>9} steps in one loop (body {} at node {}, {} nodes)",
                class::NAMES[c],
                m.max[c],
                bi,
                leaves[bi],
                size[leaves[bi] as usize]
            );
        }
        let mut tot: Vec<(u64, usize)> = out.meters.iter().enumerate().map(|(i, m)| (m.total, i)).collect();
        tot.sort_unstable();
        let q = |p: f64| tot[((tot.len() - 1) as f64 * p) as usize].0;
        let (mx, bi) = *tot.last().unwrap();
        println!(
            "  steps per body: p50 {} p90 {} p99 {} p99.9 {} max {mx} (body {bi}, node {}, {} nodes); all bodies {}",
            q(0.5),
            q(0.9),
            q(0.99),
            q(0.999),
            leaves[bi],
            size[leaves[bi] as usize],
            tot.iter().map(|x| x.0).sum::<u64>()
        );
        let mb = &out.meters[bi];
        println!(
            "  that body by class: {}",
            (0..class::N).map(|c| format!("{} {}", class::NAMES[c], mb.sum[c])).collect::<Vec<_>>().join(", ")
        );
        let mut tot_c = [0u64; class::N];
        for m in &out.meters {
            for (t, s) in tot_c.iter_mut().zip(&m.sum) {
                *t += s;
            }
        }
        println!(
            "  all bodies by class: {}",
            (0..class::N).map(|c| format!("{} {}", class::NAMES[c], tot_c[c])).collect::<Vec<_>>().join(", ")
        );
        let unresolved =
            out.recs.iter().filter(|x| x[1] == 0 || x[2] & concorde_resolve::consts::pf::UNRESOLVED != 0).count();
        println!("  records: {} unresolved or error of {}", unresolved, out.recs.len());
        // The leaves of block `use`s: what they import (traits are what body preparation takes from them).
        let uses: Vec<&[u32; 3]> = out.recs.iter().filter(|x| kind(x[0] as usize) == k::USE_TREE).collect();
        let res_def = |x: &[u32; 3]| {
            use concorde_resolve::consts::res;
            (res::class(x[1]) == res::DEF && x[2] & concorde_resolve::consts::pf::REST_MASK == 0)
                .then(|| res::payload(x[1]) as usize)
        };
        let traits = uses
            .iter()
            .filter(|x| res_def(x).is_some_and(|d| d0[d][1] & 0xFF == concorde_resolve::consts::dk::TRAIT))
            .count();
        let globs = uses.iter().filter(|x| head[x[0] as usize] >> 16 & k::F_GLOB != 0).count();
        println!(
            "  use leaves: {} records, {} resolved to an item, {} to a trait, {} globs",
            uses.len(),
            uses.iter().filter(|x| res_def(x).is_some()).count(),
            traits,
            globs
        );
        // `--unresolved N`: the N most common texts of the paths (expression, type, pattern, bound) left unresolved, and
        // their number.
        if let Some(top) = args.iter().position(|a| a == "--unresolved").and_then(|i| args.get(i + 1)?.parse().ok()) {
            let (tok_lo, tok_hi) = (s.tok_lo.as_slice(), s.tok_hi.as_slice());
            let text = |nd: usize| {
                let (a, b) = (tok_lo[nd] as usize, tok_hi[nd] as usize);
                let mut t = String::new();
                for i in a..b.min(a + 24) {
                    let (lo, hi) = (f.ex.toks.lo[i], f.ex.toks.hi[i]);
                    t.push_str(&String::from_utf8_lossy(f.ex.src.text(lo, hi)));
                }
                t
            };
            let mut hist: std::collections::HashMap<String, usize> = Default::default();
            for x in &out.recs {
                let kd = kind(x[0] as usize);
                // `<T>::name` (no trait) is type-relative: the checker resolves it.
                let qself_ty = head[x[0] as usize] >> 16 & k::F_QSELF != 0 && s.payload.as_slice()[x[0] as usize] == 0;
                let path = matches!(kd, k::E_PATH | k::TY_PATH | k::PAT_PATH | k::TRAIT_BOUND) && !qself_ty;
                if path && (x[1] == 0 || x[2] & concorde_resolve::consts::pf::UNRESOLVED != 0) {
                    *hist.entry(format!("{:?} {}", kd, text(x[0] as usize))).or_default() += 1;
                }
            }
            let mut v: Vec<_> = hist.into_iter().collect();
            v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            println!("  unresolved paths: {} ({} texts)", v.iter().map(|x| x.1).sum::<usize>(), v.len());
            for (t, c) in v.iter().take(top) {
                println!("  unresolved {c:>5} {t}");
            }
        }
        if let Some(path) = args.iter().position(|a| a == "--dump").and_then(|i| args.get(i + 1)) {
            let txt: Vec<String> = out.recs.iter().map(|x| format!("{} {} {}", x[0], x[1], x[2])).collect();
            std::fs::write(path, txt.join("\n")).unwrap();
        }
        println!("  header depth overflows {}", r.status.as_slice()[concorde_resolve::consts::st::DEPTH_OVERFLOW]);
    }
}
