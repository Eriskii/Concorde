//! Two runs of the resolver on the same input give the same tables. The std graph is resolved 60 times in one process
//! and every run's tables (but the per-round change counts and the order of the `extern crate` rows, which depend on
//! the order the threads ran in) must be the first's: a fault that depends on timing (a race, or a value the kernels
//! read before anything wrote it) shows in some runs and not in others. One such flagged a header path PRIVATE in
//! about 1 run of 25: out-of-line helpers wrote the thread's fuel through `thread` references (`shaders/common.metal`,
//! docs/GPU-SAFETY.md "Out-of-line calls"; `concorde-gpu/tests/call_conv.rs` checks the sources for that pattern).

mod common;
use common::World;
use concorde_resolve::resolve_headers;
use std::hash::{DefaultHasher, Hash, Hasher};

fn hash<T: Hash>(s: &[T]) -> u64 {
    let mut x = DefaultHasher::new();
    s.hash(&mut x);
    x.finish()
}

#[test]
fn std_graph_runs_agree() {
    let w = World::std(&[
        "core",
        "compiler_builtins",
        "alloc",
        "libc",
        "unwind",
        "cfg_if",
        "hashbrown",
        "std_detect",
        "rustc_demangle",
        "adler2",
        "miniz_oxide",
        "memchr",
        "gimli",
        "object",
        "addr2line",
        "panic_abort",
        "panic_unwind",
        "std",
    ]);
    let first = w.r.paths();
    for run in 1..60 {
        let r = resolve_headers(&w.stack.ctx, &w.corpus.input()).unwrap();
        macro_rules! same {
            ($($f:ident),*) => {
                $( assert_eq!(hash(r.$f.as_slice()), hash(w.r.$f.as_slice()), "run {run}: table {}", stringify!($f)); )*
            };
        }
        same!(
            counts,
            d0,
            d1,
            dvis,
            cinfo,
            croot,
            croot_def,
            ekey,
            eperm,
            pre_val,
            pre_vis,
            eval,
            evis,
            epos,
            gkey,
            gval,
            glob0,
            gtarget,
            gseg,
            gp_of_imp,
            imp0,
            imp1,
            imp2,
            istate,
            explicit_pre,
            inject,
            cprelude
        );
        let paths = r.paths();
        assert_eq!(paths.len(), first.len(), "run {run}: path count");
        if let Some(p) = (0..paths.len()).find(|&p| paths[p] != first[p]) {
            panic!("run {run}: header path {p}: {:?}, first run {:?}", paths[p], first[p]);
        }
    }
}
