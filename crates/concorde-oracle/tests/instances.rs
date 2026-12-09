//! End-to-end tests of the `instances` dump (trait-method resolution) on `tests/cases/instances.rs`.
//! Expected values are rustc 1.99.1's own answers. Needs `RUSTC_BOOTSTRAP=1 cargo test -p concorde-oracle --features rustc`.

mod common;

use std::collections::HashSet;

use common::*;

/// The `{closure ...}` and `{async-closure ...}` types printed in a record's text, nested ones included.
fn closure_types(line: &str) -> Vec<&str> {
    let mut v = vec![];
    for (i, _) in line.match_indices("{closure ").chain(line.match_indices("{async-closure ")) {
        let mut depth = 0;
        for (j, c) in line[i..].char_indices() {
            match c {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        v.push(&line[i..i + j + 1]);
                        break;
                    }
                }
                _ => {}
            }
        }
    }
    v
}

#[test]
fn instances_resolve_trait_methods() {
    let r = run("instances", &["--instances"]);
    assert_eq!(r.code, 0, "{}", r.stderr);
    let (call, sel) =
        (|k: &str| r.one("instances", &format!("call\t{k}\t")), |k: &str| r.one("instances", &format!("sel\t{k}\t")));
    // Impl method; default method (the trait's own def, full args); overriding impl; blanket impl; impls per trait arg.
    assert!(
        call("instances::Speak::speak<instances::Dog>")
            .contains("\tinst=instances::{impl#0}::speak\tkind=item\timpl=instances::{impl#0}\t")
    );
    let l = call("instances::Speak::twice<instances::Dog>");
    assert!(l.contains("\tinst=instances::Speak::twice<instances::Dog>\tkind=item\timpl=-\t"), "{l}");
    assert!(l.ends_with("\tcaller=instances::generic<instances::Dog, instances::Dog>"), "{l}");
    assert!(call("instances::Speak::twice<instances::Cat>").contains("\tinst=instances::{impl#1}::twice\t"));
    assert!(
        call("instances::Name::name<instances::Dog>")
            .contains("\tinst=instances::{impl#2}::name<instances::Dog>\tkind=item\timpl=instances::{impl#2}\t")
    );
    assert!(call("instances::Conv::conv<instances::Dog, u8>").contains("\tinst=instances::{impl#3}::conv\t"));
    assert!(call("instances::Conv::conv<instances::Dog, char>").contains("\tinst=instances::{impl#4}::conv\t"));
    // Trait object, closure, fn pointer shim, derived Clone; selection; associated types, normalized.
    let l = call("instances::Speak::speak<dyn instances::Speak>");
    assert!(l.contains("\tinst=instances::Speak::speak<dyn instances::Speak>\tkind=virtual#3\timpl=-\t"), "{l}");
    let l = call("core::ops::function::Fn::call<{closure instances::main::{closure#0}}, (u32,)>");
    assert!(l.contains("\tinst=instances::main::{closure#0}\tkind=item\timpl=-\t"), "{l}");
    assert!(call("core::clone::Clone::clone<instances::Pair>").contains("\tinst=instances::{impl#5}::clone\t"));
    assert!(call("core::ops::function::FnOnce::call_once<fn(), ()>").contains("\tkind=shim:fn_ptr\t"));
    assert!(call("core::clone::Clone::clone<fn(u32) -> u32>").contains("\tkind=shim:clone\timpl=-\t"));
    assert!(
        sel("<instances::Dog as instances::Name>")
            .ends_with("\tsrc=impl\timpl=instances::{impl#2}\timpl_args=instances::Dog")
    );
    assert!(
        sel("<instances::Dog as instances::Conv<u8>>").ends_with("\tsrc=impl\timpl=instances::{impl#3}\timpl_args=-")
    );
    assert!(sel("<dyn instances::Speak as instances::Speak>").contains("\tsrc=object\timpl=-\timpl_args=-"));
    assert!(sel("<fn() as core::ops::function::FnOnce<()>>").contains("\tsrc=builtin:fn_pointer\t"));
    assert!(sel("<fn(u32) -> u32 as core::clone::Clone>").contains("\tsrc=builtin:clone\t"));
    assert!(
        sel("<{closure instances::main::{closure#0}} as core::ops::function::Fn<(u32,)>>")
            .contains("\tsrc=builtin:closure\t")
    );
    assert!(r.has("instances", "proj\t<instances::Dog as instances::Conv<u8>>::Out\tty=u64"));
    assert!(r.has("instances", "proj\t<instances::Dog as instances::Conv<char>>::Out\tty=alloc::string::String"));
    assert!(
        r.has("instances", "<core::slice::iter::Iter<i32> as core::iter::traits::iterator::Iterator>::Item\tty=&i32")
    );
    // One record per (tag, key), sorted; `--all` does not include `instances`; deterministic.
    let keys: Vec<_> = r.lines("instances").iter().map(|l| l.split('\t').take(2).collect::<Vec<_>>()).collect();
    assert!(keys.windows(2).all(|w| w[0] < w[1]), "keys not unique and sorted");
    assert!(!run("instances", &["--all"]).sections.contains_key("instances"));
    assert_eq!(r.stdout, run("instances", &["--instances"]).stdout, "two runs differ");
}

#[test]
fn instances_walk_and_filter() {
    // `bodies`: non-generic bodies only (closures too, with identity args): `generic`'s calls are invisible.
    let r = run("instances", &["--instances", "--oracle-walk=bodies"]);
    assert_eq!(r.code, 0, "{}", r.stderr);
    assert!(r.has("instances", "call\tinstances::Speak::twice<instances::Cat>\t"));
    assert!(!r.has("instances", "call\tinstances::Conv::conv<instances::Dog, u8>\t"));
    assert!(
        r.has("instances", "call\tcore::ops::arith::Add::add<&i32, i32>\t")
            && r.has("instances", "caller=instances::main::{closure#1}")
    );
    // `--oracle-filter` selects the walked bodies by instance text; sel/proj follow the harvested calls.
    let r = run("instances", &["--instances", "--oracle-filter", "instances::generic"]);
    let calls: Vec<&str> = r.with_prefix("instances", "call\t").iter().map(|l| l.split('\t').nth(1).unwrap()).collect();
    assert_eq!(calls, ["instances::Conv::conv<instances::Dog, u8>", "instances::Speak::twice<instances::Dog>"]);
    assert!(r.lines("instances").iter().all(|l| !l.contains("instances::Name")));
    assert_eq!(run("instances", &["--instances", "--oracle-walk=nope"]).code, 2);
}

#[test]
fn instances_describe_closure_types() {
    let r = run("instances", &["--instances"]);
    assert_eq!(r.code, 0, "{}", r.stderr);
    let clo = |k: &str| r.one("instances", &format!("closure\t{k}\t")).to_string();
    // The kind is what rustc inferred (from the bound the closure is passed against), the signature is untupled and
    // the upvars are the tupled captures.
    assert!(clo("{closure instances::main::{closure#0}}").ends_with("\tkind=Fn\tsig=fn(u32) -> u32\tupvars=(&u32,)"));
    assert!(clo("{closure instances::main::{closure#1}}").ends_with("\tkind=FnMut\tsig=fn(&i32) -> i32\tupvars=()"));
    assert!(
        clo("{async-closure instances::main::{closure#3}}")
            .ends_with("\tkind=Fn\tsig=async fn(u32) -> u32\tupvars=(&u32,)")
    );
    // A std closure that occurs only inside other closures' parent args.
    let sum = "{closure core::iter::traits::accum::{impl#12}::sum::{closure#0}<core::iter::adapters::map::Map<core::slice::iter::Iter<i32>, {closure instances::main::{closure#1}}>>}";
    assert!(clo(sum).ends_with("\tkind=FnMut\tsig=fn(i32, i32) -> i32\tupvars=()"));
    // Every closure type printed in a call/sel/proj record (keys, inst, caller, proj ty) has a record, and every
    // record is for a type that occurs somewhere.
    let keys: HashSet<&str> =
        r.with_prefix("instances", "closure\t").iter().map(|l| l.split('\t').nth(1).unwrap()).collect();
    let mut seen = HashSet::new();
    for l in r.lines("instances").iter().filter(|l| !l.starts_with("closure\t")) {
        for c in closure_types(l) {
            assert!(keys.contains(c), "no closure record for {c} (in {l})");
            seen.insert(c);
        }
    }
    assert_eq!(seen, keys);
    assert!(!r.lines("instances").iter().any(|l| l.starts_with("closure\t") && l.contains("{error}")));
}
