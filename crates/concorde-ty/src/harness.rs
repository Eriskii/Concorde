//! Test harness: the std crate graph (or any crates on disk) loaded with concorde-resolve's stand-in for concorde-load,
//! resolved and lowered. It goes away when concorde-load and concorde-expand feed the type stages directly.

use crate::input::{TokenView, TyInput, TyWellKnown};
use crate::tables::Lowered;
use concorde_resolve::harness::{Corpus, CrateSpec, Stack, stdgraph};
use concorde_resolve::{ArenaView, Resolved, resolve_headers};

pub const STD_CRATES: [&str; 18] = [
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

pub struct World {
    pub stack: Stack,
    pub corpus: Corpus,
    pub r: Resolved,
    pub wk: TyWellKnown,
}

impl World {
    pub fn new(specs: Vec<CrateSpec>) -> Result<World, String> {
        World::new_with(specs, &crate::FuelOpts::from_env())
    }

    /// `new` with the shaders built with the given fuel options.
    pub fn new_with(specs: Vec<CrateSpec>, fuel: &crate::FuelOpts) -> Result<World, String> {
        let mut stack = Stack::new()?;
        crate::register_with(&mut stack.ctx, fuel)?;
        let corpus = Corpus::build(&stack, specs)?;
        let r = resolve_headers(&stack.ctx, &corpus.input())?;
        let syms = corpus.symbols();
        let wk = TyWellKnown::from_lookup(|s| syms.get(s.as_bytes()).copied());
        Ok(World { stack, corpus, r, wk })
    }

    pub fn std(names: &[&str]) -> Result<World, String> {
        World::new(stdgraph::std_graph(Some(names)))
    }

    pub fn std_all() -> Result<World, String> {
        World::std(&STD_CRATES)
    }

    pub fn input(&self) -> TyInput<'_> {
        let p = &self.corpus.parsed;
        TyInput {
            arena: ArenaView::of(&p.ast),
            n_nodes: p.ast.n_nodes,
            dead: Some(&self.corpus.dead),
            res: &self.r,
            tokens: TokenView { kind: &p.lex.kind, aux: &p.lex.aux, lo: &p.lex.lo, hi: &p.lex.hi, src: &p.bytes },
            wk: &self.wk,
        }
    }

    pub fn lower(&self) -> Result<Lowered, String> {
        crate::lower_headers(&self.stack.ctx, &self.input())
    }
}
