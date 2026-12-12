//! The resident drain (`gpu::resident::drain_lane`, `chk_drain_lanes`): the twin against `Infer::drain`, and the GPU
//! against the twin, on a hand-made type table that has every case of `Infer::step` (variables of each class, chains,
//! const variables, the occurs check, aliases, `dyn`, fn pointers), on a lane that runs out of fuel, and on every drain
//! of core's oracle selection. Parallel unification (`gpu::punify`, `chk_punify`): a drain it does not mark resolves
//! every variable as `Infer::drain` does, on the same table and on every drain of core's selection. GPU tests run with `CONCORDE_CHECK_GPU=1` (first runs: `CONCORDE_GPU_MAX_MS=100`),
//! serially (`--test-threads=1`); the selection needs `CONCORDE_CHECK_ORACLE` (see `tests/oracle.rs`).

use concorde_check::gpu::census;
use concorde_check::gpu::resident::{self, Caps, Lane, LaneOut};
use concorde_check::gpu::resident_metal::{self, DrainGpu, DrainIn};
use concorde_check::gpu::tys::Tys;
use concorde_check::infer::Infer;
use concorde_ty::consts::{CONST_TAG, UNSET, ck, tf, tk, ty};
use concorde_ty::interner::TyView;
use concorde_ty::solve_cpu::Tcx;

/// A type table built by hand: the preseeded primitives, then whatever a test adds.
struct Table {
    ents: Vec<[u32; 4]>,
    pool: Vec<u32>,
}

impl Table {
    fn new() -> Table {
        let mut t = Table { ents: vec![[0; 4]], pool: vec![0] };
        let prim = |k| [k, 0, 0, 0];
        for k in [tk::BOOL, tk::CHAR, tk::STR, tk::NEVER] {
            t.ents.push(prim(k));
        }
        for i in 0..6 {
            t.ents.push([tk::INT, i, 0, 0]);
        }
        for i in 0..6 {
            t.ents.push([tk::UINT, i, 0, 0]);
        }
        for i in 0..4 {
            t.ents.push([tk::FLOAT, i, 0, 0]);
        }
        t.ents.push([tk::ERROR, 0, 0, tf::HAS_ERROR]);
        t.ents.push([tk::TUPLE, 1, 0, 0]);
        assert_eq!(t.ents.len() as u32, ty::UNIT + 1);
        t
    }

    fn list(&mut self, elems: &[u32]) -> u32 {
        if elems.is_empty() {
            return 1;
        }
        self.pool.push(elems.len() as u32);
        let id = self.pool.len() as u32;
        self.pool.extend_from_slice(elems);
        id
    }

    fn flags_of(&self, t: u32) -> u32 {
        if t == UNSET || t == 0 || t & CONST_TAG != 0 { 0 } else { self.ents[t as usize][3] }
    }

    fn ty(&mut self, k: u32, a: u32, b: u32, kids: &[u32]) -> u32 {
        let f = kids.iter().fold(0, |f, &c| f | self.flags_of(c));
        self.ents.push([k, a, b, f]);
        self.ents.len() as u32 - 1
    }

    fn infer(&mut self, v: u32, class: u32) -> u32 {
        self.ents.push([tk::INFER, v, class, tf::HAS_INFER]);
        self.ents.len() as u32 - 1
    }

    fn tuple(&mut self, e: &[u32]) -> u32 {
        let l = self.list(e);
        self.ty(tk::TUPLE, l, 0, e)
    }

    fn adt(&mut self, def: u32, args: &[u32]) -> u32 {
        let l = self.list(args);
        self.ty(tk::ADT, def, l, args)
    }

    fn cnst(&mut self, words: &[u32]) -> u32 {
        CONST_TAG | self.list(words)
    }

    /// The interner of this table, with flags as `Tcx` computes them (consts included): what every drain reads.
    fn tcx(&self) -> Tcx {
        Tcx::from_view(TyView { ents: &self.ents, pool: &self.pool, n_types: self.ents.len() }, self.pool.len())
    }
}

/// `Infer::drain` on `pairs` from `ivar`: the table after it, the deferred pairs, steps and mismatches.
fn cpu_drain(t: &Table, ivar: &[u32], pairs: &[(u32, u32)]) -> (Vec<u32>, Vec<(u32, u32)>, u64, u64) {
    let mut tcx = t.tcx();
    let mut inf = Infer::new(ivar.len());
    inf.ivar.copy_from_slice(ivar);
    inf.eqs = pairs.to_vec();
    inf.drain(&mut tcx);
    (inf.ivar, inf.deferred, inf.st.steps, inf.st.mismatches)
}

fn twin(t: &Tcx, ivar: &mut [u32], pairs: &[(u32, u32)], caps: Caps) -> (LaneOut, Vec<(u32, u32)>) {
    let (mut stack, mut occ, mut defer) = (pairs.to_vec(), vec![], vec![]);
    let tys = Tys { ents: &t.ents, pool: &t.pool };
    let o = resident::drain_lane(&tys, ivar, &mut Lane { stack: &mut stack, occ: &mut occ, defer: &mut defer }, caps);
    (o, defer)
}

type Pairs = Vec<(u32, u32)>;

/// Two bodies' pairs over variables 0..40 (body A: 0..20, body B: 20..40), with every case of `Infer::step`.
fn sample() -> (Table, Vec<u32>, Pairs, Pairs) {
    let mut t = Table::new();
    let mut ivar = vec![UNSET; 40];
    let v: Vec<u32> = (0..40).map(|i| t.infer(i, 0)).collect();
    let int = t.infer(3, 1);
    let float = t.infer(4, 2);
    let u32_ = ty::UINT0 + 2;
    let tup = t.tuple(&[v[1], ty::BOOL]);
    let tup_occ = t.tuple(&[v[5], ty::BOOL]);
    // A chain: 10 -> 11 -> 12 (unbound).
    ivar[10] = v[11];
    ivar[11] = v[12];
    let proj_args = t.list(&[v[13]]);
    let proj = t.ty(tk::ALIAS_PROJ, 900, proj_args, &[v[13]]);
    let c7 = t.cnst(&[ck::INFER, 7, 0, 0]);
    let c8 = t.cnst(&[ck::INFER, 8, 0, 0]);
    let c_val = t.cnst(&[ck::VALUE, ty::UINT0 + 5, 4, 0]);
    let c_val2 = t.cnst(&[ck::VALUE, ty::UINT0 + 5, 5, 0]);
    let arr_v = t.ty(tk::ARRAY, ty::BOOL, c8 & !CONST_TAG, &[]);
    let arr_c = t.ty(tk::ARRAY, ty::BOOL, c_val & !CONST_TAG, &[]);
    let dyn_l = t.list(&[77, 1, 5, 1, v[14], 0]);
    let dyn_a = t.ty(tk::DYN, dyn_l, 0, &[v[14]]);
    let dyn_l2 = t.list(&[77, 1, 5, 1, ty::CHAR, 0]);
    let dyn_b = t.ty(tk::DYN, dyn_l2, 0, &[]);
    let fp_a_l = t.list(&[0, ty::BOOL, v[15]]);
    let fp_a = t.ty(tk::FN_PTR, fp_a_l, 0, &[v[15]]);
    let fp_b_l = t.list(&[1, ty::BOOL, ty::BOOL]);
    let fp_b = t.ty(tk::FN_PTR, fp_b_l, 0, &[]);
    let adt_a = t.adt(5, &[v[16], ty::BOOL]);
    let adt_b = t.adt(5, &[ty::CHAR, v[17]]);
    let a = vec![
        (v[0], tup),
        (v[1], v[2]),
        (int, u32_),
        (float, ty::BOOL),
        (v[5], tup_occ),
        (proj, ty::BOOL),
        (v[6], proj),
        (c7, c_val),
        (c7, c_val2),
        (arr_v, arr_c),
        (c8, ty::BOOL),
        (dyn_a, dyn_b),
        (fp_a, fp_b),
        (v[10], ty::CHAR),
        (adt_a, adt_b),
        (v[16], v[18]),
        (CONST_TAG | 1, ty::STR),
    ];
    // Body B: a nested tuple, a variable against a variable bound later, an error type.
    let inner = t.tuple(&[v[21], v[22]]);
    let outer = t.tuple(&[inner, v[23]]);
    let inner2 = t.tuple(&[ty::BOOL, v[24]]);
    let outer2 = t.tuple(&[inner2, ty::ERROR]);
    let b = vec![(outer, outer2), (v[25], v[24]), (v[24], ty::NEVER), (v[26], ty::STR), (v[26], ty::CHAR)];
    (t, ivar, a, b)
}

#[test]
fn twin_matches_infer_drain() {
    let (t, ivar, a, b) = sample();
    // Interleaved as one chunk's stack would be: the lanes are the bodies' subsequences.
    let mut all = vec![];
    for i in 0..a.len().max(b.len()) {
        all.extend(a.get(i));
        all.extend(b.get(i));
    }
    let (civ, cdef, csteps, cmism) = cpu_drain(&t, &ivar, &all);
    let tcx = t.tcx();
    let mut iv = ivar.clone();
    let (oa, da) = twin(&tcx, &mut iv, &a, Caps::UNBOUNDED);
    let (ob, db) = twin(&tcx, &mut iv, &b, Caps::UNBOUNDED);
    assert_eq!(iv, civ, "variable tables");
    assert_eq!((oa.steps + ob.steps) as u64, csteps, "steps");
    assert_eq!((oa.mismatches + ob.mismatches) as u64, cmism, "mismatches");
    assert!(cmism >= 5, "the sample has mismatches of every kind ({cmism})");
    let mut d = da.clone();
    d.extend(&db);
    d.sort_unstable();
    let mut c = cdef.clone();
    c.sort_unstable();
    assert_eq!(d, c, "deferred pairs");
    assert!(!da.is_empty(), "the sample defers an alias pair");
    assert_eq!(oa.status | ob.status, 0);
    assert!(civ[7] != UNSET && civ[8] != UNSET, "const variables bound");
}

fn gpu_on() -> bool {
    let on = std::env::var_os("CONCORDE_CHECK_GPU").is_some_and(|v| v == "1");
    if !on {
        eprintln!("skipping the GPU: set CONCORDE_CHECK_GPU=1 (and CONCORDE_GPU_MAX_MS=100 for first runs)");
    }
    on
}

#[test]
fn gpu_matches_twin() {
    if !gpu_on() {
        return;
    }
    let (t, ivar, a, b) = sample();
    let tcx = t.tcx();
    let mut g = DrainGpu::new().expect("Metal");
    g.set_types(&tcx.ents, &tcx.pool).unwrap();
    let (res, ms, _) = g.run(&[DrainIn { ivar: ivar.clone(), lanes: vec![a.clone(), b.clone()] }]).unwrap();
    let mut iv = ivar.clone();
    let (oa, da) = twin(&tcx, &mut iv, &a, resident_metal::lane_caps(a.len()));
    let (ob, db) = twin(&tcx, &mut iv, &b, resident_metal::lane_caps(b.len()));
    println!("GPU {ms:.3} ms: {:?}", res[0].lanes);
    assert_eq!(res[0].lanes[0].out, oa);
    assert_eq!(res[0].lanes[0].defer, da);
    assert_eq!(res[0].lanes[1].out, ob);
    assert_eq!(res[0].lanes[1].defer, db);
    assert_eq!(res[0].ivar, iv);
}

#[test]
fn gpu_fuel_runs_out_like_the_twin() {
    if !gpu_on() {
        return;
    }
    // A chain of 1,000 variables walked by every pair: a lane that needs about 40,000 steps, more than LANE_FUEL.
    let mut t = Table::new();
    let v: Vec<u32> = (0..1001).map(|i| t.infer(i, 0)).collect();
    let mut ivar = vec![UNSET; 1001];
    ivar[1..1001].copy_from_slice(&v[..1000]);
    let lane: Vec<(u32, u32)> = (0..40).map(|_| (v[1000], ty::BOOL)).collect();
    let small: Vec<(u32, u32)> = vec![(v[0], ty::BOOL)];
    let tcx = t.tcx();
    let mut g = DrainGpu::new().expect("Metal");
    g.set_types(&tcx.ents, &tcx.pool).unwrap();
    let (res, ms, _) = g.run(&[DrainIn { ivar: ivar.clone(), lanes: vec![lane.clone()] }]).unwrap();
    let mut iv = ivar.clone();
    let (o, d) = twin(&tcx, &mut iv, &lane, resident_metal::lane_caps(lane.len()));
    println!("GPU {ms:.3} ms: {:?}; twin {o:?}", res[0].lanes[0].out);
    assert_eq!(o.status, resident::st::FUEL);
    assert_eq!(o.fuel, resident_metal::LANE_FUEL);
    assert_eq!(res[0].lanes[0].out, o);
    assert_eq!(res[0].lanes[0].defer, d);
    assert_eq!(res[0].ivar, iv);
    // A lane that runs out empties the pool, so later charges of the same command buffer fail too, while lanes within
    // their free steps finish: both drains in one buffer.
    let (res, _, _) = g
        .run(&[
            DrainIn { ivar: ivar.clone(), lanes: vec![lane.clone()] },
            DrainIn { ivar: vec![UNSET], lanes: vec![small] },
        ])
        .unwrap();
    assert_eq!(res[0].lanes[0].out.status, resident::st::FUEL);
    assert_eq!(res[1].lanes[0].out.status, 0);
    assert_eq!(res[1].ivar, vec![ty::BOOL]);
}

/// Every drain of core's oracle selection, per body: the twin against `Infer::drain`, and with the GPU on, every lane
/// on the GPU against the twin.
#[test]
fn drains_of_core_match() {
    let Some(dir) = std::env::var_os("CONCORDE_CHECK_ORACLE").map(std::path::PathBuf::from) else {
        eprintln!("skipping: set CONCORDE_CHECK_ORACLE to a directory with core's typeck.txt and items.txt");
        return;
    };
    // SAFETY: before any thread of this test reads the environment (the switches are read once, on first use).
    unsafe {
        std::env::set_var("ECHK_DRAIN_TWIN", "1");
        if gpu_on() {
            std::env::set_var("ECHK_DRAIN_GPU", "0");
        }
    }
    std::thread::Builder::new().stack_size(512 << 20).spawn(move || core_body(dir)).unwrap().join().unwrap();
}

fn core_body(dir: std::path::PathBuf) {
    use concorde_check::{exec, oracle, prep};
    use concorde_front::{Options, run as front};
    let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().expect("rustc");
    let sysroot = String::from_utf8(out.stdout).unwrap().trim().to_string();
    let strip = format!("{sysroot}/lib/rustlib/src/rust/");
    let typeck = std::fs::read_to_string(dir.join("typeck.txt")).unwrap();
    let items = std::fs::read_to_string(dir.join("items.txt")).unwrap().replace("library/core/src/../../", "library/");
    let mut sel = oracle::select(&typeck, 400);
    sel.retain(|x| !x.0.starts_with("core::core_arch::") && !x.0.starts_with("core::simd::"));
    sel.sort();
    let want: Vec<String> = sel.iter().map(|x| x.0.clone()).collect();
    let mut opts = Options::new(format!("{sysroot}/lib/rustlib/src/rust/library"));
    opts.lazy = false;
    opts.bodies = true;
    let mut world = front(&opts, std::time::Instant::now()).expect("front").into_world().expect("world");
    let p = prep::prepare(&mut world, &[("core", items, strip.clone())], &[strip], &want).expect("prepare");
    drop(world);
    exec::run(&p.facts, &p.sworld, &p.tcx, &p.bodies, 2, 4000, 64);
    let t = census::last();
    println!(
        "{} bodies: {} drains, {} lanes, {} differ; GPU {} drains, {} lanes ({} finished), {} differ, {} errors, {:.1} ms",
        p.bodies.len(),
        t.twin_drains,
        t.twin_lanes,
        t.twin_differ,
        t.gpu_drains,
        t.gpu_lanes,
        t.gpu_done,
        t.gpu_differ,
        t.gpu_errors,
        t.gpu_ms
    );
    assert!(t.twin_drains > 1000, "only {} drains", t.twin_drains);
    assert_eq!(t.twin_differ, 0, "drains where the per-body twin differs from Infer::drain");
    if std::env::var_os("ECHK_DRAIN_GPU").is_some() {
        assert_eq!(t.gpu_errors, 0);
        assert_eq!(t.gpu_drains, t.twin_drains);
        assert_eq!(t.gpu_differ, 0, "lanes where the GPU differs from the twin");
        assert!(t.gpu_done > 10_000, "only {} lanes finished on the GPU", t.gpu_done);
    }
}

/// Every variable of `a` and `b` resolves to the same type.
fn equivalent(tcx: &mut Tcx, a: &[u32], b: &[u32]) -> bool {
    (0..a.len() as u32).all(|v| {
        let x = tcx.infer(v, 0);
        tcx.resolve_all(x, a) == tcx.resolve_all(x, b)
    })
}

#[test]
fn parallel_unification_matches_infer_drain() {
    use concorde_check::gpu::punify::{PCaps, drain_par};
    let (t, ivar, a, b) = sample();
    let mut tcx = t.tcx();
    // Body B alone has no mismatch: accepted, and equivalent to the sequential drain.
    let pairs_b: Vec<(u32, u32, u32)> = b.iter().map(|&(x, y)| (x, y, 1)).collect();
    let (seq_b, ..) = cpu_drain(&t, &ivar, &b);
    let mut iv = ivar.clone();
    let o = drain_par(&Tys { ents: &tcx.ents, pool: &tcx.pool }, &mut iv, &pairs_b, PCaps::DEFAULT);
    assert!(o.marked.is_empty() || o.marked == vec![1], "{:?}", o.marked);
    if o.marked.is_empty() {
        assert!(equivalent(&mut tcx, &iv, &seq_b));
    }
    // Body A has mismatches of every kind: marked (its drain is redone on the CPU).
    let pairs_a: Vec<(u32, u32, u32)> = a.iter().map(|&(x, y)| (x, y, 0)).collect();
    let mut iv = ivar.clone();
    let o = drain_par(&Tys { ents: &tcx.ents, pool: &tcx.pool }, &mut iv, &pairs_a, PCaps::DEFAULT);
    assert_eq!(o.marked, vec![0]);
    // A chain and a variable meeting two types: no mismatch, accepted.
    let mut t2 = Table::new();
    let v: Vec<u32> = (0..8).map(|i| t2.infer(i, 0)).collect();
    let tup = t2.tuple(&[v[3], ty::BOOL]);
    let tup2 = t2.tuple(&[ty::CHAR, v[4]]);
    let mut ivar2 = vec![UNSET; 8];
    ivar2[1] = v[2];
    ivar2[2] = v[5];
    let pairs = vec![(v[0], tup), (v[0], tup2), (v[1], v[6]), (v[7], v[1]), (v[6], ty::STR)];
    let (seq, ..) = cpu_drain(&t2, &ivar2, &pairs);
    let mut tcx2 = t2.tcx();
    let mut iv = ivar2.clone();
    let p: Vec<(u32, u32, u32)> = pairs.iter().map(|&(x, y)| (x, y, 0)).collect();
    let o = drain_par(&Tys { ents: &tcx2.ents, pool: &tcx2.pool }, &mut iv, &p, PCaps::DEFAULT);
    assert!(o.marked.is_empty(), "{:?}", o.marked);
    assert!(equivalent(&mut tcx2, &iv, &seq));
}

#[test]
fn gpu_parallel_unification_matches_infer_drain() {
    use concorde_check::gpu::punify_metal::{PIn, PunifyGpu};
    if !gpu_on() {
        return;
    }
    let mut t2 = Table::new();
    let v: Vec<u32> = (0..8).map(|i| t2.infer(i, 0)).collect();
    let tup = t2.tuple(&[v[3], ty::BOOL]);
    let tup2 = t2.tuple(&[ty::CHAR, v[4]]);
    let mut ivar2 = vec![UNSET; 8];
    ivar2[1] = v[2];
    ivar2[2] = v[5];
    let pairs = vec![(v[0], tup), (v[0], tup2), (v[1], v[6]), (v[7], v[1]), (v[6], ty::STR)];
    let (seq, ..) = cpu_drain(&t2, &ivar2, &pairs);
    let (t, ivar, a, b) = sample();
    let mut tcx = t.tcx();
    let mut g = PunifyGpu::new().expect("Metal");
    g.set_types(&tcx.ents, &tcx.pool).unwrap();
    // Variables 0..20 are body A's, 20..40 body B's.
    let owner: Vec<u32> = (0..40).map(|v| (v >= 20) as u32).collect();
    let ins = vec![
        PIn {
            ivar: ivar.clone(),
            pairs: a.iter().map(|&(x, y)| (x, y, 0)).collect(),
            owner: owner.clone(),
            n_bodies: 2,
        },
        PIn {
            ivar: ivar.clone(),
            pairs: b.iter().map(|&(x, y)| (x, y, 1)).collect(),
            owner: owner.clone(),
            n_bodies: 2,
        },
    ];
    let (res, ms, _, _) = g.run(&ins).unwrap();
    println!("GPU {ms:.3} ms, redone {:?}", res.iter().map(|r| (r.redone, r.cpu)).collect::<Vec<_>>());
    // Both bodies meet a mismatch: drained again sequentially on the GPU, so equal to the CPU's drain.
    assert_eq!((res[0].redone, res[0].cpu), (1, false));
    assert_eq!((res[1].redone, res[1].cpu), (1, false));
    let (seq_a, ..) = cpu_drain(&t, &ivar, &a);
    let (seq_b, ..) = cpu_drain(&t, &ivar, &b);
    assert!(equivalent(&mut tcx, &res[0].ivar, &seq_a));
    assert!(equivalent(&mut tcx, &res[1].ivar, &seq_b));
    let mut tcx2 = t2.tcx();
    g.set_types(&tcx2.ents, &tcx2.pool).unwrap();
    let ins = vec![PIn {
        ivar: ivar2.clone(),
        pairs: pairs.iter().map(|&(x, y)| (x, y, 0)).collect(),
        owner: vec![0; 8],
        n_bodies: 1,
    }];
    let (res, ..) = g.run(&ins).unwrap();
    assert_eq!((res[0].redone, res[0].cpu), (0, false));
    assert!(equivalent(&mut tcx2, &res[0].ivar, &seq));
}

/// Every drain of core's oracle selection as parallel unification: every one it does not mark is equivalent to the
/// sequential drain, and the typed results equal those of the sequential drains; with the GPU on, every drain also
/// runs on the GPU and is compared the same way.
#[test]
fn parallel_drains_of_core_match() {
    let Some(dir) = std::env::var_os("CONCORDE_CHECK_ORACLE").map(std::path::PathBuf::from) else {
        eprintln!("skipping: set CONCORDE_CHECK_ORACLE to a directory with core's typeck.txt and items.txt");
        return;
    };
    if std::env::var_os("ECHK_PAR_DRAIN").is_none() {
        eprintln!("skipping: the parallel drain is switched per process (run this test alone with ECHK_PAR_DRAIN=1)");
        return;
    }
    // SAFETY: before any thread of this test reads the environment (the switches are read once, on first use).
    unsafe {
        std::env::set_var("ECHK_PAR_CHECK", "1");
        if gpu_on() {
            std::env::set_var("ECHK_PUNIFY_GPU", "all");
        }
    }
    std::thread::Builder::new().stack_size(512 << 20).spawn(move || par_core_body(dir)).unwrap().join().unwrap();
}

fn par_core_body(dir: std::path::PathBuf) {
    use concorde_check::gpu::{punify, punify_metal};
    use concorde_check::{exec, oracle, prep};
    use concorde_front::{Options, run as front};
    let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().expect("rustc");
    let sysroot = String::from_utf8(out.stdout).unwrap().trim().to_string();
    let strip = format!("{sysroot}/lib/rustlib/src/rust/");
    let typeck = std::fs::read_to_string(dir.join("typeck.txt")).unwrap();
    let items = std::fs::read_to_string(dir.join("items.txt")).unwrap().replace("library/core/src/../../", "library/");
    let mut sel = oracle::select(&typeck, 400);
    sel.retain(|x| !x.0.starts_with("core::core_arch::") && !x.0.starts_with("core::simd::"));
    sel.sort();
    let want: Vec<String> = sel.iter().map(|x| x.0.clone()).collect();
    let mut opts = Options::new(format!("{sysroot}/lib/rustlib/src/rust/library"));
    opts.lazy = false;
    opts.bodies = true;
    let mut world = front(&opts, std::time::Instant::now()).expect("front").into_world().expect("world");
    let p = prep::prepare(&mut world, &[("core", items, strip.clone())], &[strip], &want).expect("prepare");
    drop(world);
    exec::run(&p.facts, &p.sworld, &p.tcx, &p.bodies, 2, 4000, 64);
    let t = punify::last();
    println!("{} bodies: {t:?}", p.bodies.len());
    assert!(t.drains > 1000, "only {} parallel drains", t.drains);
    assert_eq!(t.differ, 0, "parallel drains that resolve a variable differently from the sequential drain");
    assert!(t.checked + t.redone >= t.drains);
    if std::env::var_os("ECHK_PUNIFY_GPU").is_some() {
        let g = punify_metal::last();
        println!("GPU: {g:?}");
        assert_eq!(g.errors, 0);
        assert_eq!(g.differ, 0, "drains where the GPU resolves a variable differently from the sequential drain");
        assert!(g.compared > 1000, "only {} drains compared", g.compared);
    }
}
