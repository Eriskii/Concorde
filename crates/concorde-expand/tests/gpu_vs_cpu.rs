//! The Rust and the Metal interpreters must produce identical tokens for every invocation of core's first round.
#![cfg(feature = "syntax")]
mod support;
use concorde_expand::expand::{ExpandCaps, ExpandError, expand_rules_caps};
use concorde_expand::gpu::{self, GpuCaps, GpuExpander, RuleJob};
use concorde_expand::hygiene::{Hygiene, TRANSP_OPAQUE, TRANSP_SEMI};
use concorde_expand::isa::*;
use concorde_expand::matcher::MatchScratch;
use concorde_expand::program::MF_OPAQUE;
use concorde_gpu::MetalContext;
use support::corpus;

fn jobs_of(c: &corpus::Corpus) -> Vec<(u32, RuleJob)> {
    let ex = &c.ex;
    let a = &ex.arena;
    let mut v = vec![];
    for node in ex.pending_nodes() {
        if ex.is_dead(node as usize) {
            continue;
        }
        let Some(m) = ex.resolve_call(node) else { continue };
        if ex.macros[m as usize].builtin != 0 {
            continue;
        }
        let Some(delim) = a.children(node as usize).filter(|&c| a.kind(c) == concorde_expand::arena::k::DELIM).last()
        else {
            continue;
        };
        v.push((node, RuleJob { macro_id: m, args: (a.tok_lo[delim] + 1, a.tok_hi[delim] - 1) }));
    }
    v
}

#[test]
fn gpu_equals_cpu_on_core_round_zero() {
    if let Err(e) = concorde_gpu::safety::unbounded("the GPU macro expander") {
        eprintln!("skipping: {e}");
        return;
    }
    let mut c = corpus::load(&[&corpus::CORE]);
    c.ex.start();
    let jobs = jobs_of(&c);
    println!("{} jobs", jobs.len());
    let ex = &mut c.ex;
    // Hygiene contexts, identical for both interpreters.
    let mut hyg = Hygiene::default();
    let mut bases = vec![];
    for (node, j) in &jobs {
        let opaque = ex.prog.macros[j.macro_id as usize][2] & MF_OPAQUE != 0;
        let classes = ex.prog.macro_classes(j.macro_id).to_vec();
        let tok = ex.arena.tok_lo[*node as usize];
        let (_, base) = hyg.begin(j.macro_id, if opaque { TRANSP_OPAQUE } else { TRANSP_SEMI }, &classes, tok, 0);
        bases.push(base);
    }
    let caps = GpuCaps::default();
    let ecaps = ExpandCaps { tab: caps.tab_cap, ops: caps.op_cap };
    // CPU reference.
    let mut cpu_toks = ex.toks.clone();
    let mut scr = MatchScratch::new(gpu::match_caps(&caps));
    let mut cpu: Vec<Result<(usize, usize), ExpandError>> = vec![];
    for (i, (_, j)) in jobs.iter().enumerate() {
        let r = expand_rules_caps(
            &ex.prog,
            j.macro_id,
            &mut cpu_toks,
            &ex.src,
            (j.args.0 as usize, j.args.1 as usize),
            bases[i],
            &mut scr,
            ecaps,
        )
        .map(|e| (e.lo, e.hi));
        cpu.push(r);
    }
    // GPU.
    let mut mctx = MetalContext::empty().unwrap();
    mctx.set_source_salt(Some(format!("t{}", std::process::id())));
    gpu::register(&mut mctx).unwrap();
    let t0 = std::time::Instant::now();
    mctx.prewarm(&["exp_match", "exp_plan", "exp_write"]).unwrap();
    println!("shader build: {:.0} ms\n{}", t0.elapsed().as_secs_f64() * 1e3, mctx.report());
    let mut g = GpuExpander::new(&mctx, caps, ex.toks.len() + 4_000_000).unwrap();
    g.sync_program(&ex.prog).unwrap();
    g.sync_tokens(&ex.toks, &ex.src).unwrap();
    let mut gpu_toks = ex.toks.clone();
    let rjobs: Vec<RuleJob> = jobs.iter().map(|x| x.1).collect();
    let t0 = std::time::Instant::now();
    let res = g.expand(&rjobs, &bases, &mut gpu_toks, true).unwrap();
    println!("gpu expand: {:.2} ms wall; {:?}", t0.elapsed().as_secs_f64() * 1e3, g.times);
    let (mut same, mut host, mut fail, mut bad) = (0, 0, 0, vec![]);
    for (i, r) in res.iter().enumerate() {
        match (&cpu[i], r.status) {
            (Ok((lo, hi)), PS_OK) => {
                let n = hi - lo;
                let ok = n == r.n_tok as usize
                    && (0..n).all(|k| {
                        let (a, b) = (lo + k, r.out_lo as usize + k);
                        cpu_toks.kind[a] == gpu_toks.kind[b]
                            && cpu_toks.flags[a] == gpu_toks.flags[b]
                            && cpu_toks.lo[a] == gpu_toks.lo[b]
                            && cpu_toks.hi[a] == gpu_toks.hi[b]
                            && cpu_toks.aux[a] == gpu_toks.aux[b]
                            && cpu_toks.ctx[a] == gpu_toks.ctx[b]
                    });
                if ok {
                    same += 1;
                } else {
                    bad.push(format!("job {i}: tokens differ (cpu {n} tokens, gpu {})", r.n_tok));
                }
            }
            (Err(ExpandError::NoMatch(_)), MS_FAIL) => fail += 1,
            (Err(ExpandError::Match(s)), st) if *s == st => host += 1,
            (Err(ExpandError::Plan(s)), st) if *s == st => host += 1,
            (cpu_r, st) => bad.push(format!("job {i}: cpu {cpu_r:?}, gpu status {st}")),
        }
    }
    println!("identical {same}, same failure {fail}, same deferral {host}, different {}", bad.len());
    for b in bad.iter().take(10) {
        println!("  {b}");
    }
    assert!(bad.is_empty());
}
