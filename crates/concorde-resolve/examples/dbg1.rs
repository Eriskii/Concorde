use concorde_resolve::consts::{ABSENT, slot};
use concorde_resolve::harness::{Corpus, Stack, stdgraph};

fn main() {
    let stack = Stack::new().unwrap();
    let corpus = Corpus::build(&stack, stdgraph::std_graph(Some(&["core"]))).unwrap();
    let input = corpus.input();
    let name = |id: u32| {
        if id >= corpus.parsed.lex.symbol_count() as u32 { format!("_gensym{id}") } else { corpus.parsed.sym_text(id) }
    };
    let syms = corpus.symbols();
    let s_fi = syms[&b"FromIterator"[..]];
    for run in 0..6 {
        let r = concorde_resolve::resolve_headers(&stack.ctx, &input).unwrap();
        println!("--- run {run}");
        let ents = r.entries();
        for e in ents.iter().filter(|e| e.2 == s_fi && e.1 == 0) {
            let c = r.cont_def(e.0);
            let v = if e.3 == 0 {
                "PENDING".to_string()
            } else if e.3 == ABSENT {
                "ABSENT".to_string()
            } else {
                r.res_text(e.3, &name)
            };
            println!("  entry in {}: {}", r.def_path(c, &name), v);
        }
        let _ = slot::N;
    }
}
