//! `ask CRATES MODULE PATH [ns]`: resolves PATH written in MODULE (e.g. `core::marker`) of the std graph CRATES
//! (comma separated; the first is the crate of MODULE) and prints the explicit entries named by the last segment.
use concorde_resolve::consts::{NONE, NS_MACRO, NS_TYPE, NS_VALUE, seg, slot};
use concorde_resolve::harness::{Corpus, Stack, stdgraph};
use concorde_resolve::query::Query;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let crates: Vec<&str> = a[0].split(',').collect();
    let stack = Stack::new().unwrap();
    let corpus = Corpus::build(&stack, stdgraph::std_graph(Some(&crates))).unwrap();
    let r = concorde_resolve::resolve_headers(&stack.ctx, &corpus.input()).unwrap();
    let name = |id: u32| corpus.sym_text(id);
    let syms = corpus.symbols();
    // Find the module container by path.
    let target = &a[1];
    let mut scope = NONE;
    for c in 0..r.n(slot::CONTS) as u32 {
        if r.def_path(r.cont_def(c), &name) == *target {
            scope = c;
        }
    }
    assert!(scope != NONE, "module {target} not found");
    let segs: Vec<u32> = a[2]
        .split("::")
        .map(|p| match p {
            "crate" => seg::CRATE,
            "self" => seg::SELF_MOD,
            "super" => seg::SUPER,
            "Self" => seg::SELF_TY,
            p => syms[p.as_bytes()],
        })
        .collect();
    for ns in [NS_TYPE, NS_VALUE, NS_MACRO] {
        let q = Query { segs: segs.clone(), scope, def: NONE, ns };
        let o = r.query(&stack.ctx, &corpus.input().arena, &[q]).unwrap()[0];
        println!("ns {ns}: {} rest {} flags {:#x}", r.res_text(o.res, &name), o.rest, o.flags);
    }
    let last = *segs.last().unwrap();
    for (c, ns, nm, val, vis) in r.entries() {
        if nm == last && r.cont_def(c) != NONE && r.def_path(r.cont_def(c), &name).starts_with(&a[1]) {
            println!(
                "entry {} ns {ns} -> {} vis {}",
                r.def_path(r.cont_def(c), &name),
                r.res_text(val, &name),
                r.vis_text(vis, &name)
            );
        }
    }
}
