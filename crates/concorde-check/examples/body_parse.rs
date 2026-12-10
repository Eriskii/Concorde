//! The batch body parse on the full std graph: every body leaf the expander has (or the first `--limit N`) is staged
//! once and parsed by the CPU twin (`concorde_syntax::frags::cpu_parse_frags`) and, unless `--cpu-only`, by the GPU
//! (`Parser::parse_frags`). Prints the per-unit budget maxima the CPU measured (instructions against the fuel
//! `4096 + 400 * tokens`, explicit stack words), the times, and whether the two arenas and error lists are identical.
//!
//! `cargo run --release -p concorde-check --example body_parse -- [--limit N] [--cpu-only]`

use concorde_front::{Options, run};
use concorde_syntax::cpu::{CpuOptions, CpuParser, CpuSyntax, Pool, Tokens};
use concorde_syntax::frags::FragInput;
use std::time::Instant;

fn arg(name: &str) -> Option<usize> {
    let a: Vec<String> = std::env::args().collect();
    a.iter().position(|x| x == name).and_then(|i| a.get(i + 1)).and_then(|v| v.parse().ok())
}

/// Budget use of the units of one CPU pass: (units, max instructions, max fraction of the fuel, max stack words).
fn budgets(c: &CpuSyntax) -> (usize, u32, f64, u32) {
    let (mut steps, mut frac, mut sp) = (0u32, 0f64, 0u32);
    for u in c.units.iter() {
        let toks = u.desc[1].wrapping_sub(u.desc[0]);
        let fuel = 4096u64 + 400 * toks as u64;
        steps = steps.max(u.result.steps);
        frac = frac.max(u.result.steps as f64 / fuel as f64);
        sp = sp.max(u.result.max_sp);
    }
    (c.units.len(), steps, frac, sp)
}

/// The twin of the GPU's nested-body queue (`concorde_syntax::deep::queue_twin`) over the arena of a CPU pass, taken as
/// a record pool, against the pass's body table: the same units (as token ranges and entries). Returns the number of
/// units and the longest rank walk.
fn check_queue_twin(c: &CpuSyntax) -> (usize, u32) {
    let a = &c.ast;
    let n = a.n_nodes;
    let (head, parent) = (&a.head.as_slice()[..n], &a.parent.as_slice()[..n]);
    let (lo, hi) = (&a.tok_lo.as_slice()[..n], &a.tok_hi.as_slice()[..n]);
    let n_tok = hi.iter().copied().max().unwrap_or(0) as usize + 1;
    let mut s = vec![0u32; n_tok + 1];
    for &t in lo {
        s[t as usize] += 1;
    }
    let mut acc = 0;
    for x in s.iter_mut() {
        let v = *x;
        *x = acc;
        acc += v;
    }
    let (units, longest) = concorde_syntax::deep::queue_twin(head, parent, lo, hi, &s).expect("rank walk within fuel");
    let mut got: Vec<[u32; 3]> = units.iter().map(|u| [u[0], u[1], u[3]]).collect();
    let mut want: Vec<[u32; 3]> =
        c.bodies.units.as_slice()[..c.bodies.count].iter().map(|u| [u[0], u[1], u[3]]).collect();
    got.sort_unstable();
    want.sort_unstable();
    assert_eq!(got, want, "queue twin against the body table");
    (units.len(), longest)
}

fn main() {
    let h = std::thread::Builder::new().stack_size(512 << 20).spawn(real_main).unwrap();
    h.join().unwrap();
}

fn real_main() {
    let sysroot =
        String::from_utf8(std::process::Command::new("rustc").args(["--print", "sysroot"]).output().unwrap().stdout)
            .unwrap();
    let library = format!("{}/lib/rustlib/src/rust/library", sysroot.trim());
    let mut opts = Options::new(&library);
    opts.lazy = false;
    let front = run(&opts, Instant::now()).expect("front");
    let mut world = front.into_world().expect("world");
    concorde_syntax::register(&mut world.ctx).expect("register syntax");
    let ex = &mut world.ex;
    let mut leaves: Vec<u32> = (0..ex.arena.len())
        .filter(|&i| matches!(ex.arena.kind(i), concorde_check::ast::k::FN_BODY | 91) && ex.dead[i] == 0)
        .map(|i| i as u32)
        .collect();
    if let Some(n) = arg("--limit") {
        leaves.truncate(n);
    }
    let t = Instant::now();
    let st = ex.stage_bodies(&leaves).expect("stage");
    eprintln!(
        "[body_parse] staged {} bodies, {} tokens in {:.1} ms",
        st.order.len(),
        st.hi - st.lo,
        t.elapsed().as_secs_f64() * 1e3
    );
    let rel: Vec<u32> = st.starts.iter().map(|&s| s - st.lo as u32).collect();
    let toks = &ex.toks;
    let inp = FragInput {
        kind: &toks.kind[st.lo..st.hi],
        flags: &toks.flags[st.lo..st.hi],
        aux: &toks.aux[st.lo..st.hi],
        starts: &rel,
        entries: &st.entries,
        deep: true,
    };

    // CPU twin, pass by pass (to see every pass's units).
    let program: &'static concorde_syntax::program::Program =
        Box::leak(Box::new(concorde_syntax::grammar::build().expect("grammar")));
    let cpu = CpuParser::new(program).expect("cpu parser");
    let pool = Pool::new(arg("--threads").unwrap_or(8));
    let n = inp.kind.len();
    let lo: Vec<u32> = (0..n as u32).collect();
    let mut fs = rel.clone();
    fs.push(n as u32);
    let ct = Tokens { kind: inp.kind, flags: inp.flags, lo: &lo, aux: inp.aux, file_start: &fs };
    let copts = CpuOptions { file_entry: st.entries.clone(), ..CpuOptions::exact() };
    let t = Instant::now();
    let mut c = cpu.parse(&pool, &ct, &copts).expect("cpu parse");
    let mut ms_passes = vec![t.elapsed().as_secs_f64() * 1e3];
    let b0 = budgets(&c);
    eprintln!(
        "[body_parse] cpu units pass: {:.1} ms, units {}, max steps {}, max fuel use {:.4}, max stack {}",
        ms_passes[0], b0.0, b0.1, b0.2, b0.3
    );
    let mut errors = vec![];
    let mut passes = 0;
    let q = check_queue_twin(&c);
    eprintln!("[body_parse] queue twin after the units pass: {} units (= body table), longest rank walk {}", q.0, q.1);
    while passes < 8 && c.bodies.count > 0 {
        errors.append(&mut c.errors);
        let t = Instant::now();
        c = cpu.parse_bodies(&pool, &ct, c, concorde_syntax::bodies::Select::All, &copts).expect("cpu bodies");
        ms_passes.push(t.elapsed().as_secs_f64() * 1e3);
        let b = budgets(&c);
        eprintln!(
            "[body_parse] cpu body pass {passes}: {:.1} ms, units {}, max steps {}, max fuel use {:.4}, max stack {}",
            ms_passes.last().unwrap(),
            b.0,
            b.1,
            b.2,
            b.3
        );
        passes += 1;
        let q = check_queue_twin(&c);
        eprintln!(
            "[body_parse] queue twin after body pass {passes}: {} units (= body table), longest walk {}",
            q.0, q.1
        );
    }
    errors.append(&mut c.errors);
    errors.sort_by_key(|e| (e.file, e.token));
    eprintln!(
        "[body_parse] cpu total {:.1} ms, {} nodes, {} errors",
        ms_passes.iter().sum::<f64>(),
        c.ast.n_nodes,
        errors.len()
    );
    if std::env::args().any(|a| a == "--cpu-only") {
        return;
    }

    let gp = concorde_syntax::parse::Parser::new(&world.ctx).expect("gpu parser");
    for round in 0..2 {
        let t = Instant::now();
        let (g, gs) = gp.parse_frags(&world.ctx, &inp).expect("gpu parse");
        let wall = t.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "[body_parse] gpu round {round}: {wall:.1} ms wall, {gs:?}, {} nodes, {} errors",
            g.ast.n_nodes,
            g.errors.len()
        );
        if round > 0 {
            continue;
        }
        let a = &g.ast;
        let same_n = a.n_nodes == c.ast.n_nodes;
        let nn = a.n_nodes.min(c.ast.n_nodes);
        let cols = [
            ("head", a.head.as_slice(), c.ast.head.as_slice()),
            ("parent", a.parent.as_slice(), c.ast.parent.as_slice()),
            ("size", a.size.as_slice(), c.ast.size.as_slice()),
            ("tok_lo", a.tok_lo.as_slice(), c.ast.tok_lo.as_slice()),
            ("tok_hi", a.tok_hi.as_slice(), c.ast.tok_hi.as_slice()),
            ("payload", a.payload.as_slice(), c.ast.payload.as_slice()),
        ];
        let mut ok = same_n;
        for (name, x, y) in cols {
            if let Some(i) = (0..nn).find(|&i| x[i] != y[i]) {
                eprintln!("[body_parse] MISMATCH {name} at node {i}: gpu {} cpu {}", x[i], y[i]);
                ok = false;
            }
        }
        let ge: Vec<(usize, u32, &str)> = g.errors.iter().map(|e| (e.file, e.token, e.message.as_str())).collect();
        let ce: Vec<(usize, u32, &str)> = errors.iter().map(|e| (e.file, e.token, e.message.as_str())).collect();
        if ge != ce {
            eprintln!(
                "[body_parse] error lists differ: gpu {} cpu {} (first gpu {:?}, cpu {:?})",
                ge.len(),
                ce.len(),
                ge.first(),
                ce.first()
            );
            ok = false;
        }
        eprintln!("[body_parse] gpu == cpu: {ok} (nodes {} vs {})", a.n_nodes, c.ast.n_nodes);
    }
}
