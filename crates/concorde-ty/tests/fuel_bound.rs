//! The type stage's fuel bound in time (docs/GPU-SAFETY.md, `fuel.rs`): when threads run out of fuel, the stage fails
//! with the fuel error (never a result, never a retry with bigger tables), the command buffers after the one that ran
//! out stop at once, and every command buffer stays far below 100 ms. A tiny crate with a pool of 64 steps (the first
//! looping dispatch empties it), then with per-thread caps of one step (every thread that loops twice runs out); the
//! std graph with caps of one step is `#[ignore]`d: run it after the tiny cases pass.
//! GPU test, tiny cases first: `CONCORDE_GPU_MAX_MS=100 cargo test --release -p concorde-ty --test fuel_bound --
//! --test-threads=1`, then the same with `--ignored`.

use concorde_resolve::harness::{stdgraph, write_crate};
use concorde_ty::fuel::{self, FuelOpts};
use concorde_ty::harness::World;
use concorde_ty::{Caps, Limits};
use std::time::Instant;

const TINY: &str = r#"
pub struct S<T> { x: T }
pub trait Tr { type A; fn f(&self) -> Self::A; }
pub trait Sub: Tr {}
impl<T> Tr for S<T> { type A = T; fn f(&self) -> T { loop {} } }
pub fn g<U: Tr>(a: S<u8>, b: &[u16], c: U::A) -> (u8, [u16; 4]) { loop {} }
"#;

fn tiny(opts: &FuelOpts) -> World {
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("concorde-ty-fuel-bound");
    let spec = write_crate(&dir, "tiny", &[("lib.rs", TINY)], 2021, &[]);
    World::new_with(vec![spec], opts).unwrap()
}

/// Lowers `w` once and returns the fuel error, the GPU time of each command buffer and the wall time (ms). The run
/// must fail on fuel, and so must `lower_headers` (no retry).
fn out_of_fuel(w: &World, what: &str) -> (String, Vec<f64>, f64) {
    let input = w.input();
    let (lim, caps) = (Limits::for_nodes(input.n_nodes), Caps::for_nodes(input.n_nodes));
    // The wall time is the GPU's and the host's, not the build of the kernels (new fuel options are new sources).
    w.stack.ctx.prewarm(&concorde_ty::kernel_names()).unwrap();
    let t = Instant::now();
    let run = concorde_ty::lower_once(&w.stack.ctx, &input, lim, caps);
    let ms = t.elapsed().as_secs_f64() * 1e3;
    let (e, gpu) = match run {
        Ok(l) => {
            let e = fuel::check(l.interner.fuel.as_slice()).expect_err("a run out of fuel passed the fuel check");
            eprintln!("{what}: command buffers {:.2?} ms (worst cases {:.1?} ms)", l.stats.gpu_ms, l.stats.bound_ms);
            for (k, taken, pool, stopped) in fuel::pools(l.interner.fuel.as_slice()) {
                eprintln!(
                    "  buffer {k}: took {taken} of {pool}{}",
                    if stopped { ", stopped at its start" } else { "" }
                );
            }
            (e, l.stats.gpu_ms.clone())
        }
        // A GPU error after running out (an early return left a table unwritten) still names the fuel first.
        Err(e) => (e, vec![]),
    };
    eprintln!("{what}: {ms:.1} ms wall: {e}");
    assert!(e.contains("ran out of fuel"), "{what}: {e}");
    let again = w.lower().err().expect("lower_headers must fail when a command buffer ran out of fuel");
    assert!(again.contains("ran out of fuel"), "{what}: {again}");
    (e, gpu, ms)
}

#[test]
fn tiny_crate_out_of_fuel_fails_fast() {
    // The real fuel first: the run passes, and every command buffer fits its time.
    let w = tiny(&FuelOpts::default());
    let l = w.lower().unwrap();
    eprintln!("real fuel: command buffers {:.2?} ms (worst cases {:.1?} ms)", l.stats.gpu_ms, l.stats.bound_ms);
    assert!(l.stats.bound_ms.iter().all(|&b| b <= concorde_gpu::safety::TARGET_MS));
    assert!(!fuel::pools(l.interner.fuel.as_slice()).is_empty());
    for opts in
        [FuelOpts { pool: Some(64), ..Default::default() }, FuelOpts { kernel_cap: Some(1), ..Default::default() }]
    {
        let w = tiny(&opts);
        let (e, gpu, ms) = out_of_fuel(&w, &format!("{opts:?}"));
        assert!(e.contains("pool of command buffer"), "{e}");
        assert!(gpu.iter().all(|&g| g < 100.0), "{opts:?}: command buffers {gpu:.1?} ms");
        assert!(ms < 1000.0, "{opts:?}: {ms:.1} ms wall");
    }
}

#[test]
fn many_supertraits_fit_tight_and_wide_fuel() {
    let mut src = String::from("pub trait Root { type Out; }\n");
    for i in 0..160 {
        src.push_str(&format!("pub trait B{i} {{}}\n"));
    }
    src.push_str("pub trait Big: B0");
    for i in 1..150 {
        src.push_str(&format!(" + B{i}"));
    }
    src.push_str(" where Self: B150");
    for i in 151..160 {
        src.push_str(&format!(" + B{i}"));
    }
    src.push_str(" + Root {}\n");
    src.push_str("pub trait Sub: Big {}\n");
    src.push_str("pub fn f<T: Sub>(x: T::Out) -> T::Out { x }\n");
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("concorde-ty-fuel-supers");
    let spec = write_crate(&dir, "supers", &[("lib.rs", &src)], 2021, &[]);
    let w = World::new_with(vec![spec], &FuelOpts::default()).unwrap();
    let input = w.input();
    let (lim, caps) = (Limits::for_nodes(input.n_nodes), Caps::for_nodes(input.n_nodes));
    for run_lim in [lim, lim.widened()] {
        let l = concorde_ty::lower_once(&w.stack.ctx, &input, run_lim, caps).unwrap();
        fuel::check(l.interner.fuel.as_slice()).unwrap();
        assert!(l.stats.bound_ms.iter().all(|&b| b <= concorde_gpu::safety::TARGET_MS));
    }
}

#[test]
#[ignore = "the std graph: run after the tiny case passes"]
fn std_graph_out_of_fuel_fails_fast() {
    let opts = FuelOpts { kernel_cap: Some(1), ..Default::default() };
    let w = World::new_with(stdgraph::std_graph(None), &opts).unwrap();
    let (e, gpu, _) = out_of_fuel(&w, "std graph, caps of one step");
    assert!(e.contains("pool of command buffer 0"), "{e}");
    assert!(gpu.iter().all(|&g| g < 100.0), "command buffers {gpu:.1?} ms");
}
