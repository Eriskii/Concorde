//! Item counts per crate after cfg stripping, against the numbers in `docs/CENSUS.md` (sanity ranges: the census
//! counted after macro expansion with a different tool), and consistency of the marks the loader writes.

mod support;

use concorde_syntax::ast;
use std::collections::BTreeMap;
use support::load;

const ITEM_KINDS: &[u16] = &[
    ast::MOD,
    ast::EXTERN_CRATE,
    ast::USE,
    ast::FN,
    ast::STRUCT,
    ast::UNION,
    ast::ENUM,
    ast::TRAIT,
    ast::IMPL,
    ast::TYPE_ALIAS,
    ast::CONST,
    ast::STATIC,
    ast::EXTERN_BLOCK,
    ast::MACRO_CALL,
    ast::MACRO_RULES,
    ast::MACRO2,
];

#[derive(Default, Debug)]
struct Counts {
    items: usize,
    dead: usize,
    macro_rules: usize,
    uses: usize,
    mods: usize,
    attrs: usize,
    inert: usize,
    expand: usize,
}

#[test]
fn item_counts_and_marks() {
    let ld = load(0, |o| o.lazy = false);
    let (head, mark, tok_lo) = (ld.head(), ld.mark(), ld.tok_lo());
    let mut by: BTreeMap<String, Counts> = BTreeMap::new();
    let mut f = 0;
    for i in 0..ld.n_nodes {
        while ld.file_tok[f + 1] <= tok_lo[i] {
            f += 1;
        }
        let c = by.entry(ld.crates[ld.files[f].crate_id as usize].name.clone()).or_default();
        let k = ast::kind_of(head[i]);
        let dead = mark[i] & 1 != 0;
        if ITEM_KINDS.contains(&k) {
            c.items += 1;
            c.dead += dead as usize;
        }
        if !dead {
            c.macro_rules += (k == ast::MACRO_RULES) as usize;
            c.uses += (k == ast::USE) as usize;
            c.mods += (k == ast::MOD) as usize;
        }
        if k == ast::ATTR {
            c.attrs += 1;
            c.inert += (mark[i] & 2 != 0) as usize;
            c.expand += (mark[i] & 4 != 0) as usize;
        }
    }
    eprintln!(
        "{:<26} {:>7} {:>6} {:>6} {:>6} {:>6} {:>7} {:>7} {:>6}",
        "crate", "items", "dead", "macros", "uses", "mods", "attrs", "inert", "expand"
    );
    for (n, c) in &by {
        eprintln!(
            "{n:<26} {:>7} {:>6} {:>6} {:>6} {:>6} {:>7} {:>7} {:>6}",
            c.items, c.dead, c.macro_rules, c.uses, c.mods, c.attrs, c.inert, c.expand
        );
    }
    let (core, alloc, std) = (&by["core"], &by["alloc"], &by["std"]);
    // CENSUS.md: macro_rules / macro definitions 321+76, 18+1, 27+9; modules 409, 89, 261; uses 1479, 620, 1205.
    // Arena counts are before expansion and exclude definitions that macros generate, so the ranges are loose.
    let within = |name: &str, got: usize, want: usize| {
        assert!(got * 100 >= want * 75 && got * 100 <= want * 135, "{name}: {got} vs census {want}");
    };
    within("core macro_rules", core.macro_rules, 321);
    within("alloc macro_rules", alloc.macro_rules, 18);
    within("std macro_rules", std.macro_rules, 27);
    within("core uses", core.uses, 1479);
    within("alloc uses", alloc.uses, 620);
    within("std uses", std.uses, 1205);
    // Dead items inside loaded files: the census puts it at 4% of all items, i.e. about 8% of the items of the
    // files that are loaded (the other 50% are in files never read).
    let items = core.items + alloc.items + std.items;
    let dead = core.dead + alloc.dead + std.dead;
    let pct = dead as f64 * 100.0 / items as f64;
    eprintln!("core+alloc+std: {dead} of {items} items dead = {pct:.1}%");
    assert!((3.0..20.0).contains(&pct), "{pct}");
    // Marks: an EXPAND attribute is a cfg_attr (never also dead-owner-less), and no cfg error happened.
    assert_eq!(ld.stats.cfg_errors, 0);
    assert!(core.expand > 0 && core.inert > core.expand);
    // Every dead node's subtree is dead, and a dead node's tokens are all marked dead in `strip`.
    let (size, tok_hi, strip) = (ld.size(), ld.tok_hi(), ld.strip());
    let mut checked = 0;
    for i in (0..ld.n_nodes).step_by(7) {
        if mark[i] & 1 != 0 {
            assert!(mark[i..i + size[i] as usize].iter().all(|&m| m & 1 != 0), "subtree of {i}");
            assert!(strip[tok_lo[i] as usize..tok_hi[i] as usize].iter().all(|&s| s & 1 != 0), "tokens of {i}");
            checked += 1;
        }
    }
    assert!(checked > 100);
    // Doc comments and inert attributes are marked as tokens.
    let kind = ld.kind();
    assert!((0..ld.n_tokens).step_by(11).all(|t| (kind[t] == 19) == (strip[t] & 8 != 0)));
    let doc_bytes: usize =
        (0..ld.n_tokens).filter(|&t| strip[t] & 8 != 0).map(|t| (ld.hi()[t] - ld.lo()[t]) as usize).sum();
    eprintln!("doc comments: {:.1}% of source bytes", doc_bytes as f64 * 100.0 / ld.src_len as f64);
    let inert_tokens = strip.iter().filter(|&&s| s & 2 != 0).count();
    eprintln!("inert attribute tokens: {inert_tokens} of {}", ld.n_tokens);
}
