//! The CPU version (`concorde_resolve::cpu`) and the GPU kernels must agree exactly: same defs, same name table, same
//! import resolutions and same header paths, on the std graph and on small crates.

mod common;
use common::World;
use concorde_resolve::consts::{slot, st};
use concorde_resolve::cpu::resolve_cpu;

fn compare(w: &World) {
    let c = resolve_cpu(&w.corpus.input(), true);
    let r = &w.r;
    assert_eq!(c.n_defs(), r.n(slot::DEFS), "def count");
    assert_eq!(c.t.conts.len(), r.n(slot::CONTS), "container count");
    assert_eq!(c.t.ekey.len(), r.n(slot::ENTRIES), "entry count");
    for (d, def) in r.defs().iter().enumerate() {
        let u = &c.t.defs[d];
        assert_eq!(
            (def.node, def.kind, def.attrs, def.name, def.parent, def.module, def.cidx, def.krate, def.vis),
            (u.node, u.kind, u.attrs, u.name, u.parent, u.module, u.cidx, u.krate, u.vis),
            "def {d}"
        );
    }
    let gi = r.imports();
    assert_eq!(gi.len(), c.t.imports.len(), "import count");
    for (k, im) in gi.iter().enumerate() {
        assert_eq!(im.res, c.t.import_res(k), "import {k}: {}", r.segs_text(&im.segs, &|id| w.name(id)));
    }
    let gpu_entries = r.entries();
    for (e, g) in gpu_entries.iter().enumerate() {
        let (key, sh) = (c.t.ekey[e], c.t.sym_bits);
        let ours = (
            (key >> (sh + 2)) as u32,
            ((key >> sh) & 3) as u32,
            (key & ((1 << sh) - 1)) as u32,
            c.t.eval[e],
            c.t.evis[e],
        );
        // Gensym names differ by construction; everything else must be equal.
        if ours.2 < w.corpus.sym_text_count() {
            assert_eq!(*g, ours, "entry {e}");
        } else {
            assert_eq!((g.0, g.1, g.3, g.4), (ours.0, ours.1, ours.3, ours.4), "entry {e}");
        }
    }
    let s = r.status.as_slice();
    assert_eq!(s[st::UNRESOLVED], c.t.unresolved, "unresolved imports");
    assert_eq!(s[st::DUPLICATES], c.t.duplicates, "duplicates");
    let gp = r.paths();
    assert_eq!(gp.len(), c.paths.len(), "path count");
    for (p, (g, u)) in gp.iter().zip(&c.paths).enumerate() {
        assert_eq!(g, u, "path {p} (node {})", g.0);
    }
}

#[test]
fn std_graph() {
    compare(&World::std(&[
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
    ]));
}

#[test]
fn small_crates() {
    compare(&common::one_crate(
        "small",
        &[(
            "lib.rs",
            "pub mod a { pub use crate::b::*; pub struct X; pub enum E { A, B(u8) } } pub mod b { pub use crate::a::X as Y; pub struct Z<T>(T); impl<T> Z<T> { fn f(&self) -> T { loop {} } } }
             pub use a::*; use b::{Y, Z as ZZ}; use a::E::*; pub trait Tr { type O; fn g(&self) -> Self::O; } pub fn h() -> Option<u8> { None } use nothing::here;",
        )],
    ));
}

/// A crate root with 40 `extern crate` items, each named from a module (through the extern prelude, which the root's
/// items join): more than the 32 rows the table of them held, which the kernels filled in their own order and cut
/// silently (the world of a program and its macro host has more than 32, cargo corpus p02). Past its rows the run is
/// repeated with a larger table; every alias resolves, as on the CPU.
#[test]
fn many_root_extern_crates() {
    let mut root = String::new();
    let mut uses = String::new();
    for i in 0..40 {
        root.push_str(&format!("extern crate dep as a{i:02};\n"));
        uses.push_str(&format!("    pub use a{i:02}::m::S as S{i:02};\n"));
    }
    root.push_str(&format!("pub mod inner {{\n{uses}}}\n"));
    let w = common::crates(&[
        ("dep", &[("lib.rs", "pub mod m { pub struct S; }")], 2021, &[]),
        ("top", &[("lib.rs", &root)], 2021, &[("dep", 0)]),
    ]);
    compare(&w);
    assert_eq!(w.r.status.as_slice()[st::UNRESOLVED], 0, "unresolved imports");
    assert!(w.r.stats.retries > 0, "the table of 32 rows overflowed and the run was repeated");
    assert_eq!(
        w.show("top", "inner::S39", concorde_resolve::consts::NS_TYPE),
        w.show("top", "a00::m::S", concorde_resolve::consts::NS_TYPE)
    );
}

/// Imports whose whole path names a module: `use crate as name;`, `use super as name;`, `use $crate as ..` (icu's
/// baked data: `pub mod icu { pub use crate as properties; }`, then `icu::properties::provider::..`). The last
/// segment was looked up as a name and never found; now the walk takes it too, and the binding is the module.
#[test]
fn imports_naming_modules() {
    let w = common::crates(&[
        (
            "dep",
            &[("lib.rs", "pub mod m { pub struct S; pub mod n { pub use super as up; pub use crate as top; } }")],
            2021,
            &[],
        ),
        (
            "top",
            &[(
                "lib.rs",
                "pub mod provider { pub struct Marker; pub enum E { A } }
                 pub mod icu { pub use crate as properties; pub use super as sup; pub use crate::{self as again}; }
                 use crate as root;
                 pub use dep::m::n::top as deptop;
                 pub fn f(_: icu::properties::provider::Marker, _: root::provider::E) {}",
            )],
            2021,
            &[("dep", 0)],
        ),
    ]);
    compare(&w);
    assert_eq!(w.r.status.as_slice()[st::UNRESOLVED], 0, "unresolved imports");
    let ty = concorde_resolve::consts::NS_TYPE;
    let marker = w.show("top", "provider::Marker", ty);
    assert_eq!(w.show("top", "icu::properties::provider::Marker", ty), marker);
    assert_eq!(w.show("top", "icu::sup::provider::Marker", ty), marker);
    assert_eq!(w.show("top", "icu::again::provider::Marker", ty), marker);
    assert_eq!(w.show("top", "root::provider::E", ty), w.show("top", "provider::E", ty));
    assert_eq!(w.show("top", "deptop::m::S", ty), w.show("dep", "m::S", ty));
    assert_eq!(w.show("dep", "m::n::up::S", ty), w.show("dep", "m::S", ty));
}

/// A header path with a leading `::` names an extern crate even beside a module of that name (miniz_oxide's `inflate`
/// has `mod core;` and writes `f: &mut ::core::fmt::Formatter<'_>`): header paths dropped the `::` and found the module.
#[test]
fn global_header_paths() {
    let w = common::crates(&[
        ("dep", &[("lib.rs", "pub mod m { pub struct S; } pub trait Tr { type A; }")], 2021, &[]),
        (
            "top",
            &[(
                "lib.rs",
                "pub mod inner { pub mod dep { pub struct Local; }
                   pub fn f(_: ::dep::m::S, _: dep::Local) {}
                   pub struct W<T: ::dep::Tr>(<T as ::dep::Tr>::A); }",
            )],
            2021,
            &[("dep", 0)],
        ),
    ]);
    compare(&w);
}
