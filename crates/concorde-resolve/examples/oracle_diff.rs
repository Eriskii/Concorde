//! Compares our resolution of a std crate with a dump of the rustc oracle.
//! `oracle_diff CRATE RESOLVE.TXT [limit]` (the oracle was run with `--resolve` on that crate alone).
use concorde_resolve::harness::oracle::{Compare, OracleDump, shown};
use concorde_resolve::harness::{Corpus, Stack, stdgraph};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let krate = args[0].as_str();
    let text = std::fs::read_to_string(&args[1]).unwrap();
    let limit: usize = args.get(2).and_then(|v| v.parse().ok()).unwrap_or(15);
    let dump = OracleDump::parse(&text);
    println!("oracle: {} names, {} paths", dump.names.len(), dump.paths.len());
    let with_bodies = args.iter().any(|a| a == "--bodies");
    let stack = Stack::new().unwrap();
    let all = [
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
    ];
    let corpus = Corpus::build_opts(
        &stack,
        stdgraph::std_graph(Some(if with_bodies { &["core"][..] } else { &all[..] })),
        with_bodies,
    )
    .unwrap();
    let k = corpus.specs.iter().position(|c| c.name == krate).unwrap();
    let r = concorde_resolve::resolve_headers(&stack.ctx, &corpus.input()).unwrap();
    let cmp = Compare { corpus: &corpus, r: &r, ctx: &stack.ctx, krate: k };
    let d = cmp.names(&dump, limit);
    println!("NAMES  {}", d.summary());
    for (title, v) in [("wrong", &d.wrong), ("missed", &d.missed), ("vis wrong", &d.vis_wrong)] {
        for s in shown(v) {
            println!("  {title}: {s}");
        }
    }
    let strip = format!(
        "{}/lib/rustlib/src/rust/",
        String::from_utf8(std::process::Command::new("rustc").args(["--print", "sysroot"]).output().unwrap().stdout)
            .unwrap()
            .trim()
    );
    if with_bodies {
        let t = std::time::Instant::now();
        let nodes = corpus.body_nodes();
        let got =
            r.resolve_bodies(&stack.ctx, &corpus.input().arena, corpus.input().hygiene, &nodes, false).unwrap().paths();
        println!(
            "{} bodies, {} body paths resolved in {:.1} ms",
            nodes.len(),
            got.len(),
            t.elapsed().as_secs_f64() * 1e3
        );
        let d = cmp.bodies(&dump, &got, &strip, limit);
        println!("BODIES {}", d.summary());
        for (title, v) in [("wrong", &d.wrong), ("missed", &d.missed)] {
            for s in shown(v) {
                println!("  {title}: {s}");
            }
        }
        return;
    }
    let d = cmp.paths(&dump, &strip, limit);
    println!("PATHS  {}", d.summary());
    for (title, v) in [("wrong", &d.wrong), ("missed", &d.missed)] {
        for s in shown(v) {
            println!("  {title}: {s}");
        }
    }
}
