//! The front on one user crate with no GPU work at all, for replaying an input that misbehaved on the GPU without
//! running it there (GPU safety): the load, the item rounds and every body on the CPU (the body parser's twin), the
//! splice into buffers nothing is submitted with, and then the GPU stages' twins with their loop counts: the early body
//! batch on the parser's exact twin (the GPU's units and steps), the arena's shape, the body resolver's walks (count
//! passes of the full pass and of the header pass) and the header resolution's CPU version.
//! `examples/cpu_replay.rs` prints it; `tests/replay.rs` checks it on inputs that once tripped the watchdog.

use crate::adapt::{self, CrateMap};
use crate::{inputs, splice, upload};
use concorde_expand::driver::Expander;
use concorde_expand::syntax_glue::Syn;
use concorde_gpu::MetalContext;
use concorde_load::{LoadOptions, Loader, UserCrate};
use concorde_resolve::twin::{self, Meter};
use std::path::Path;

/// One pass of the parser's twin over the early batch.
#[derive(Clone, Debug, Default)]
pub struct PassSteps {
    pub units: usize,
    /// The most interpreter steps one unit took, and that unit's fuel (`4096 + 400 * tokens`).
    pub max_steps: u32,
    pub max_fuel: u32,
    pub total_steps: u64,
    /// The most steps per token of its range one unit took (`steps / (end - start)`), and the longest range.
    pub max_per_token: f64,
    pub max_range: u32,
    /// Units that ended with an error (code, steps).
    pub failed: Vec<(u32, u32)>,
}

/// What the replay saw.
#[derive(Clone, Debug, Default)]
pub struct Replay {
    /// The expander's diagnostics about parse errors.
    pub parse_errors: Vec<String>,
    pub early: Vec<PassSteps>,
    pub n_nodes: usize,
    /// The user crate's node range in the staged arena.
    pub user: (u32, u32),
    /// Nodes whose subtree is empty, leaves its parent's or follows it (`parent < node` and nesting).
    pub bad_nodes: usize,
    /// The walk twins' meters over every body and over the user crate's bodies, and how many ran out of fuel.
    pub all: Meter,
    pub user_walks: Meter,
    pub out_of_fuel: usize,
    /// The header resolution's CPU version: defs and header paths.
    pub defs: usize,
    pub header_paths: usize,
}

fn library() -> std::path::PathBuf {
    let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().expect("rustc");
    std::path::PathBuf::from(String::from_utf8(out.stdout).unwrap().trim()).join("lib/rustlib/src/rust/library")
}

/// Replays the front on the user crate `root` (edition 2021) and the whole std graph.
pub fn run(root: &Path) -> Result<Replay, String> {
    let root = std::fs::canonicalize(root).map_err(|e| format!("{}: {e}", root.display()))?;
    let mut lo = LoadOptions::new(library());
    lo.user = Some(UserCrate {
        name: root.file_stem().unwrap().to_string_lossy().into(),
        root: root.clone(),
        edition: 2021,
        debug: true,
        features: vec![],
        cfgs: vec![],
    });
    let mut ld = Loader::new(0)?.load(lo)?;
    let map = CrateMap::new(&ld);
    let mut ex = adapt::expander(&mut ld, &map);
    adapt::link_empty_roots(&mut ld, &map, &ex);
    let mut syn = Syn::shared()?;
    ex.start();
    let mut out = Replay { early: early_batch(&ex)?, ..Default::default() };
    ex.round(&mut syn)?;
    ex.run(&mut syn, 199)?;
    ex.expand_header_types(&mut syn, 8)?;
    crate::bodies::expand_all(&mut ex, &mut syn, None, None, None)?;
    out.parse_errors = ex.diags.iter().filter(|d| d.msg.contains("parse error")).map(|d| d.msg.clone()).collect();

    // Buffers only: creating the device and allocating submit nothing.
    let ctx = MetalContext::empty()?;
    let nm = inputs::intern_names(&mut ex);
    let cols = splice::Cols::alloc(&ctx, ex.arena.len())?;
    let mut tb = upload::TokBufs::alloc(&ctx, &ex)?;
    upload::par(tb.tasks(&ex));
    let (merged, cols) = splice::splice(&ex, &ld, &map, cols, None)?;
    let staged = inputs::stage(&ctx, &ex, &nm, &merged, cols, tb)?;
    let n = staged.n_nodes;
    out.n_nodes = n;
    out.user = merged.range.last().copied().unwrap_or((0, 0));
    let (parent, size) = (&staged.parent.as_slice()[..n], &staged.size.as_slice()[..n]);
    out.bad_nodes = (0..n)
        .filter(|&i| {
            let (s, p) = (size[i] as usize, parent[i]);
            let inside = p == u32::MAX || ((p as usize) < i && i + s <= p as usize + size[p as usize] as usize);
            s == 0 || i + s > n || !inside
        })
        .count();

    let view = staged.arena();
    let ta = twin::arena(&view, staged.resolve_input().hygiene);
    let flags = &staged.node_flags.as_slice()[..n];
    for &b in &merged.body_leaves {
        let (mut m, mut o) = (Meter::default(), 0u32);
        twin::body_count(&ta, b, &mut m, &mut o);
        twin::head_count(&ta, flags, b, &mut m, &mut o);
        out.out_of_fuel += (o != 0) as usize;
        out.all.merge(&m);
        if (out.user.0..out.user.1).contains(&b) {
            out.user_walks.merge(&m);
        }
    }
    let c = concorde_resolve::cpu::resolve_cpu(&staged.resolve_input(), true);
    (out.defs, out.header_paths) = (c.n_defs(), c.paths.len());
    Ok(out)
}

/// The early body batch (`crate::early`) on the GPU parser's exact CPU twin: the leaves that are live and linked right
/// after `Expander::start`, their tokens one after another, parsed as fragments with the GPU's decomposition, then
/// every body pass.
fn early_batch(ex: &Expander) -> Result<Vec<PassSteps>, String> {
    use concorde_expand::arena::k;
    use concorde_syntax::cpu::{CpuOptions, CpuParser, CpuSyntax, Pool, Tokens};
    let (mut kind, mut flags, mut aux, mut starts, mut entries) = (vec![], vec![], vec![], vec![], vec![]);
    for leaf in crate::bodies::unparsed_leaves(ex, 0) {
        let entry = match ex.arena.kind(leaf as usize) {
            k::FN_BODY => concorde_expand::parse::ENTRY_BLOCK,
            concorde_syntax::ast::CONST_INIT => concorde_expand::parse::ENTRY_EXPR,
            _ => continue,
        };
        let (a, b) = (ex.arena.tok_lo[leaf as usize] as usize, ex.arena.tok_hi[leaf as usize] as usize);
        starts.push(kind.len() as u32);
        entries.push(entry);
        kind.extend_from_slice(&ex.toks.kind[a..b]);
        flags.extend_from_slice(&ex.toks.flags[a..b]);
        aux.extend_from_slice(&ex.toks.aux[a..b]);
    }
    let program = concorde_syntax::grammar::build()?;
    let parser = CpuParser::new(&program)?;
    let pool = Pool::new(8);
    let n = kind.len();
    let lo: Vec<u32> = (0..n as u32).collect();
    let mut fs = starts.clone();
    fs.push(n as u32);
    let toks = Tokens { kind: &kind, flags: &flags, lo: &lo, aux: &aux, file_start: &fs };
    let opts = CpuOptions { file_entry: entries, ..CpuOptions::exact() };
    let pass = |cpu: &CpuSyntax| {
        let mut p = PassSteps { units: cpu.units.len(), ..Default::default() };
        for u in cpu.units.iter() {
            let s = u.result.steps;
            p.total_steps += s as u64;
            let range = u.desc[1].saturating_sub(u.desc[0]);
            p.max_range = p.max_range.max(range);
            p.max_per_token = p.max_per_token.max(s as f64 / range.max(1) as f64);
            if s > p.max_steps {
                p.max_steps = s;
                p.max_fuel = 4096 + 400 * (u.desc[1] - u.desc[0]);
            }
            if u.result.err_code != 0 {
                p.failed.push((u.result.err_code, s));
            }
        }
        p
    };
    let mut cpu = parser.parse(&pool, &toks, &opts)?;
    let mut out = vec![pass(&cpu)];
    while out.len() <= 8 && cpu.bodies.count > 0 {
        cpu = parser.parse_bodies(&pool, &toks, cpu, concorde_syntax::bodies::Select::All, &opts)?;
        out.push(pass(&cpu));
    }
    Ok(out)
}
