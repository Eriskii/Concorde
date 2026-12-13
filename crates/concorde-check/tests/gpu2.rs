//! The gpu2 kernels against their twins (docs/GPU-FIRST.md): tiny hand-made inputs here; the std hello's workloads
//! through `examples/gpu2_bench.rs --gpu` (every result compared there too). First runs at `CONCORDE_GPU_MAX_MS=100`.

use concorde_check::gpu2::intern::{self, Base, KIND_LIST, KIND_TY, Requests, wr};
use concorde_ty::consts::tk;
use concorde_ty::interner::TyView;
use concorde_ty::solve_cpu::Tcx;

/// A base of a few types and lists: `[0]`, bool, i32, usize, `&bool`, the list `[1, 2]`, `(bool, i32)`.
fn base() -> (Vec<[u32; 4]>, Vec<u32>) {
    let pool = vec![0, 2, 1, 2];
    let ents = vec![
        [0; 4],
        [tk::BOOL, 0, 0, 0],
        [tk::INT, 2, 0, 0],
        [tk::UINT, 5, 0, 0],
        [tk::REF, 1, 0, 0],
        [tk::TUPLE, 2, 0, 0],
    ];
    (ents, pool)
}

struct B(Requests, u32);

impl B {
    fn push(&mut self, kind: u8, words: &[(u32, u8)]) -> u32 {
        let r = &mut self.0;
        let level = words.iter().filter(|w| w.1 != wr::PLAIN).map(|w| r.level[w.0 as usize] + 1).max().unwrap_or(0);
        r.kind.push(kind);
        r.off.push(r.words.len() as u32);
        r.len.push(words.len() as u32);
        r.level.push(level);
        r.body.push(self.1);
        for &(w, t) in words {
            r.words.push(w);
            r.wref.push(t);
        }
        r.n() as u32 - 1
    }
}

/// Two bodies that make the same terms (and one the base has), lists at two levels, a const reference.
fn requests() -> Requests {
    let p = wr::PLAIN;
    let mut b = B(Requests::default(), 0);
    for body in 0..3 {
        b.1 = body;
        let l = b.push(KIND_LIST, &[(2, p), (3, p)]);
        let t = b.push(KIND_TY, &[(tk::TUPLE, p), (l, wr::LIST), (0, p)]);
        let r = b.push(KIND_TY, &[(tk::REF, p), (t, wr::TY), (0, p)]);
        let args = b.push(KIND_LIST, &[(r, wr::TY), (1, p)]);
        b.push(KIND_TY, &[(tk::ADT, p), (77, p), (args, wr::LIST)]);
        // Terms of the base: `&bool` and the list `[1, 2]`.
        b.push(KIND_TY, &[(tk::REF, p), (1, p), (0, p)]);
        b.push(KIND_LIST, &[(1, p), (2, p)]);
        if body == 1 {
            let c = b.push(KIND_LIST, &[(1, p), (2, p), (9, p), (0, p)]);
            let a = b.push(KIND_LIST, &[(c, wr::CONST)]);
            b.push(KIND_TY, &[(tk::ADT, p), (78, p), (a, wr::LIST)]);
        }
    }
    b.0
}

#[test]
fn twin_equals_today_interner() {
    let (ents, pool) = base();
    let req = requests();
    let tcx = Tcx::from_view(TyView { ents: &ents, pool: &pool, n_types: ents.len() }, pool.len());
    let want = intern::replay_out(&req, &tcx);
    let b = Base::new(&ents, &pool);
    let (order, off) = req.level_order();
    for threads in [1, 3] {
        let tw = intern::Twin::new(&req, &b, 10);
        assert_eq!(tw.run(threads, &order, &off), want);
    }
    // The base's terms keep their ids; the repeats take the first request's.
    assert_eq!(want.ids[5], 4);
    assert_eq!(want.ids[6], 2);
    assert_eq!(want.ids[0], want.ids[7]);
}

#[test]
fn gpu_libraries_compile_cold_in_under_a_second() {
    let mut ctx = concorde_gpu::MetalContext::empty().unwrap();
    let salt = format!("t{}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos());
    ctx.set_source_salt(Some(salt));
    ctx.add_libraries(&concorde_check::gpu2::intern_metal::specs()).unwrap();
    ctx.add_libraries(&concorde_check::gpu2::probe_metal::specs()).unwrap();
    println!("{}", ctx.report());
    for lib in ctx.libraries().into_iter().filter(|l| l.label.starts_with("concorde-check/gpu2")) {
        assert!(lib.total_ms() < 1000.0, "{} took {:.0} ms", lib.label, lib.total_ms());
    }
}

#[test]
fn intern_gpu_equals_twin() {
    let (ents, pool) = base();
    let req = requests();
    let b = Base::new(&ents, &pool);
    let (order, off) = req.level_order();
    let want = intern::Twin::new(&req, &b, 10).run(1, &order, &off);
    let mut g = concorde_check::gpu2::intern_metal::InternGpu::new().unwrap();
    let (got, rep) = g.run(&req, &b).unwrap();
    println!("{rep:?}");
    assert_eq!(got, want);
}

/// Five calls: `(&Foo).m()` (inherent, by value), `bar.m()` with `Bar: Deref<Target = Foo>` (inherent at the second
/// step, autoref'd), `b.t()` on `bool` with `Tr::t(&self)` in scope (a solver goal), the same out of scope (no
/// candidate), and a call whose receiver holds a variable (the CPU's).
fn probe_data() -> concorde_check::gpu2::probe::ProbeData {
    use concorde_check::gpu2::probe::{ProbeData, flag};
    let u = u32::MAX;
    let (s_def, w_def, tr, m, t, imp) = (10u32, 11u32, 40u32, 50u32, 51u32, 30u32);
    let ents = vec![
        [0, 0, 0, 0],
        [tk::BOOL, 0, 0, 0],
        [tk::ADT, s_def, 1, 0],
        [tk::REF, 2, 0, 0],
        [tk::ADT, w_def, 1, 0],
        [tk::PARAM, 0, 99, concorde_ty::consts::tf::HAS_PARAM],
        [tk::REF, 5, 0, concorde_ty::consts::tf::HAS_PARAM],
    ];
    let mut input0 = vec![u; 22];
    let mut ngen = vec![0u32; 22];
    input0[20] = 3;
    input0[21] = 6;
    ngen[21] = 1;
    let simp_s = (14 << 24) | s_def;
    ProbeData {
        ents,
        pool: vec![0],
        recv: vec![3, 4, 1, 1, 1],
        name: vec![m, m, t, t, t],
        env: vec![0; 5],
        pick: vec![20, 20, 21, u, u],
        flags: vec![0, 0, 0, 0, flag::INFER],
        scope_off: vec![0, 0, 0, 1, 1, 1],
        scope: vec![tr],
        chain_off: vec![0; 6],
        chain: vec![],
        dr_env: vec![0],
        dr_ty: vec![4],
        dr_val: vec![2],
        sl_key: vec![],
        sl_val: vec![],
        ih_simp: vec![simp_s],
        ih_name: vec![m],
        ih_off: vec![0, 1],
        ih_impl: vec![imp],
        ih_item: vec![20],
        mb_name: vec![t],
        mb_off: vec![0, 1],
        mb_trait: vec![tr],
        mb_item: vec![21],
        def_input0: input0,
        def_ngen: ngen,
        boxed: 999,
    }
}

#[test]
fn probe_twin_equals_today_structures() {
    use concorde_check::gpu2::probe::{self, st};
    let d = probe_data();
    let maps = probe::Maps::new(&d);
    let mut tcx = Tcx::from_view(TyView { ents: &d.ents, pool: &d.pool, n_types: d.ents.len() }, d.pool.len());
    let got: Vec<_> = (0..d.n()).map(|p| probe::decide(&d, p)).collect();
    let want: Vec<_> = (0..d.n()).map(|p| probe::reference(&d, &maps, &mut tcx, p)).collect();
    let key = |x: &probe::Decision| (x.status, x.step, x.mode, x.item, x.n_inh, x.n_tc, x.n_hits, x.hits.clone());
    assert_eq!(got.iter().map(key).collect::<Vec<_>>(), want.iter().map(key).collect::<Vec<_>>());
    assert_eq!((got[0].status, got[0].step, got[0].mode, got[0].item), (st::INH, 0, 0, 20));
    assert_eq!((got[1].status, got[1].step, got[1].mode, got[1].item), (st::INH, 1, 1, 20));
    assert_eq!((got[2].status, got[2].step, got[2].mode, got[2].hits.clone()), (st::NEED, 0, 1, vec![(40, 21)]));
    assert_eq!(got[3].status, st::NONE);
    assert_eq!(got[4].status, st::CPU);
}

#[test]
fn probe_gpu_equals_twin() {
    use concorde_check::gpu2::probe;
    let d = probe_data();
    let want: Vec<_> = (0..d.n()).map(|p| probe::decide(&d, p)).collect();
    let mut g = concorde_check::gpu2::probe_metal::ProbeGpu::new(&d).unwrap();
    let (got, rep) = g.run(&d).unwrap();
    println!("{rep:?}");
    assert_eq!(got, want);
}
