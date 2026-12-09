//! Runs the resolution repeatedly and reports the first import whose result differs between runs.
use concorde_resolve::harness::{Corpus, Stack, stdgraph};

fn main() {
    let names: Vec<String> = std::env::args().skip(1).collect();
    let names: Vec<&str> = if names.is_empty() { vec!["core"] } else { names.iter().map(String::as_str).collect() };
    let stack = Stack::new().unwrap();
    let corpus = Corpus::build(&stack, stdgraph::std_graph(Some(&names))).unwrap();
    let input = corpus.input();
    let name = |id: u32| corpus.sym_text(id);
    let base = concorde_resolve::resolve_headers(&stack.ctx, &input).unwrap();
    let b = base.imports();
    let bt = base.entries();
    let (bd0, bd1) = (
        base.d0.as_slice()[..base.n(concorde_resolve::consts::slot::DEFS)].to_vec(),
        base.d1.as_slice()[..base.n(concorde_resolve::consts::slot::DEFS)].to_vec(),
    );
    let bgt = base.gtarget.as_slice()[..base.n(concorde_resolve::consts::slot::GLOBS)].to_vec();
    for run in 0..8 {
        let r = concorde_resolve::resolve_headers(&stack.ctx, &input).unwrap();
        let a = r.imports();
        let t = r.entries();
        let nd = r.n(concorde_resolve::consts::slot::DEFS);
        println!(
            "  entries differ: {} d0 differ: {} d1 differ: {} gtarget differ: {}",
            (0..t.len()).filter(|&i| t[i] != bt[i]).count(),
            (0..nd).filter(|&i| r.d0.as_slice()[i] != bd0[i]).count(),
            (0..nd).filter(|&i| r.d1.as_slice()[i] != bd1[i]).count(),
            (0..bgt.len()).filter(|&i| r.gtarget.as_slice()[i] != bgt[i]).count()
        );
        let diffs: Vec<_> = (0..a.len()).filter(|&i| a[i].res != b[i].res).collect();
        println!("run {run}: {} imports differ from run 0", diffs.len());
        for &i in diffs.iter().take(6) {
            let m = r.def_path(r.cont_def(a[i].module), &name);
            println!(
                "  in {m}: use {} base {:?} now {:?}",
                r.segs_text(&a[i].segs, &name),
                b[i].res.map(|x| r.res_text(x, &name)),
                a[i].res.map(|x| r.res_text(x, &name))
            );
        }
    }
}
