//! Parent chains as long as the program nests: a left-associative `a + b + ...` of N terms is N binary nodes deep,
//! which is legal input. An item declared in a block at the bottom of such a chain makes the resolver's and the type
//! stage's walks to the root that long; their fuel (`concorde_resolve::consts::fuel::UP`, concorde-ty's `Up`) must
//! not mistake it for a runaway loop. Run with `--test-threads=1`.

mod common;

use concorde_front::{Options, run};
use concorde_load::UserCrate;
use concorde_resolve::consts::{pf, res, slot};

/// Terms of the chain: well past the old budget of 1,024 steps (resolve) and 4,096 (types).
const TERMS: usize = 6000;

#[test]
fn an_item_under_a_long_expression_chain() {
    let dir = std::env::temp_dir().join(format!("concorde-deep-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // `{ item } + 1 + 1 + ...`: the block is the leftmost operand, at the bottom of the left spine.
    let mut chain =
        String::from("{ struct Deep(u8); impl Deep { fn get(&self) -> u8 { self.0 } } Deep(1).get() as u32 }");
    for _ in 0..TERMS {
        chain.push_str(" + 1");
    }
    let src = format!("fn deep() -> u32 {{ ({chain}) }}\nfn main() {{ let _ = deep(); }}\n");
    let root = dir.join("main.rs");
    std::fs::write(&root, src).unwrap();
    let mut o = Options::new(common::library_dir());
    o.bodies = true;
    o.user = Some(UserCrate {
        name: "deep".into(),
        root: root.clone(),
        edition: 2021,
        debug: true,
        features: vec![],
        cfgs: vec![],
    });
    let f = run(&o, std::time::Instant::now()).expect("front");
    let s = &f.staged;
    let r = &f.resolved;
    let np = r.n(slot::PATHS);
    // The impl's self type `Deep`, a header path of an item at the bottom of the chain: resolved (to the struct).
    let (tl, th) = (s.tok_lo.as_slice(), s.tok_hi.as_slice());
    let text = |n: u32| {
        (tl[n as usize]..th[n as usize])
            .map(|t| {
                String::from_utf8_lossy(f.ex.src.text(f.ex.toks.lo[t as usize], f.ex.toks.hi[t as usize])).to_string()
            })
            .collect::<String>()
    };
    let deep: Vec<(u32, u32)> = (0..np)
        .filter(|&p| text(r.pnode.as_slice()[p]) == "Deep")
        .map(|p| (r.pres.as_slice()[p], r.pflags.as_slice()[p]))
        .collect();
    assert!(!deep.is_empty(), "the impl header path");
    for (res_, flags) in deep {
        assert_eq!(res::class(res_), res::DEF, "`Deep` resolves ({res_:x}, flags {flags:x})");
        assert_eq!(flags & (pf::UNRESOLVED | pf::IN_BODY), 0);
    }
    let _ = std::fs::remove_dir_all(dir);
}
