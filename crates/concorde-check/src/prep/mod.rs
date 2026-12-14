//! Everything that needs the GPU front half: the std world's tables copied into owned Rust data, and the selected
//! bodies parsed, macro-expanded, flattened and name-resolved (`bodies`, batched). After preparation the Metal context
//! is not needed.

mod anon;
mod bodies;
pub mod deleg;
pub mod deleg_body;
mod facts_build;
mod flat;
pub mod flatten;
pub mod for_await;
pub mod locals;
mod pin_sig;
pub mod preflat;
pub mod records;
pub mod synth;
mod tail;
mod tait;

pub use bodies::{
    BodyBatch, BodySrc, QUERY_CHUNK, items_by_tok, par_map, par_map_mut, par_map_threads, prepare, prepare_batch,
    prepare_sig_consts, resolve_flat, why,
};
pub use facts_build::BlockUses;
use flat::PickedGuard;
pub use flat::{Flat, Picked, Records, block_uses_beside, prepare_flat, prepare_flat_ahead};

use crate::ast::{Body, NONE};
use crate::facts::Facts;
use concorde_front::World;
use concorde_resolve::bodies::BodyRes;
use concorde_resolve::consts::dk;
use concorde_ty::dump::{DefPaths, Dump, OracleItems};
use concorde_ty::solve_cpu::{Tcx, World as SWorld};

pub struct Prepared {
    pub facts: Facts,
    pub sworld: SWorld,
    pub tcx: Tcx,
    pub bodies: Vec<Body>,
    /// Oracle path of each body's root.
    pub body_paths: Vec<String>,
    pub file_of: FileMap,
    pub stats: PrepStats,
}

#[derive(Default, Debug)]
pub struct PrepStats {
    pub wanted: usize,
    pub found: usize,
    pub macro_made: usize,
    pub not_fn: usize,
    pub no_body: usize,
    pub expand_invocations: usize,
    pub queries: usize,
    pub ms: Vec<(&'static str, f64)>,
}

/// Global byte offset -> (file path as the oracle spells it, offset in the file).
pub struct FileMap {
    pub starts: Vec<u32>,
    pub names: Vec<String>,
    pub base_len: u32,
}

impl FileMap {
    pub fn locate(&self, lo: u32) -> Option<(&str, u32)> {
        if lo >= self.base_len || lo == NONE {
            return None;
        }
        let f = self.starts.partition_point(|&s| s <= lo).checked_sub(1)?;
        Some((&self.names[f], lo - self.starts[f]))
    }
    /// `FILE:LO-HI` as the oracle prints spans.
    pub fn key(&self, sp: [u32; 2]) -> Option<String> {
        let (f, lo) = self.locate(sp[0])?;
        let (_, hi_loc) = self.locate(sp[1].saturating_sub(1))?;
        Some(format!("{f}:{lo}-{}", hi_loc + 1))
    }
}

pub fn dump_with_items<'a>(
    corpus: &'a concorde_resolve::harness::Corpus,
    resolved: &'a concorde_resolve::Resolved,
    lowered: &'a concorde_ty::Lowered,
    items: &[(&str, String, String)],
) -> Dump<'a> {
    let mut dump = Dump::new(corpus, resolved, lowered, Default::default());
    if items.is_empty() {
        return dump;
    }
    // The span join reads defs and spans only (no paths), so the overrides go into the same dump.
    let mut overrides = std::collections::HashMap::new();
    let p = &corpus.parsed;
    let has_exp = p.paths.last().is_some_and(|x| x.as_os_str() == "<expansion>");
    let n_files = if has_exp { p.paths.len().saturating_sub(1) } else { p.paths.len() };
    let starts = &p.file_start[..n_files.min(p.file_start.len())];
    let base_len = if has_exp {
        p.file_start.get(n_files).copied().unwrap_or(0)
    } else {
        p.file_start.last().copied().unwrap_or(u32::MAX)
    };
    let (tok_hi, lex_lo, lex_hi) =
        (p.ast.tok_hi.as_slice(), p.lex.lo.as_slice(), p.lex.hi.as_slice());
    let n_toks = lex_hi.len();
    for (krate, text, strip) in items {
        let oi = OracleItems::parse(text);
        if let Some(c) = corpus.specs.iter().position(|c| c.name == *krate) {
            let c_id = c as u32;
            overrides.extend(dump.join_paths(&oi, c_id, strip));
            // Also adopt rustc's path overrides for named items whose DefPath carries a disambiguator
            // (`ForceResult::Leaf#1`, colliding with a type parameter of the same name) or an enclosing
            // anonymous const block (`Swizzle::concat_swizzle::{constant#0}::SimdShuffleIdx`). Locate by
            // source byte offset (`file_start`) so body-parsed inner items match their original file spans too.
            let mut special: concorde_cpu::FxMap<&str, Vec<(&str, &str)>> = concorde_cpu::FxMap::default();
            for (span, entries) in &oi.by_span {
                for (path, kind) in entries {
                    if matches!(kind.as_str(), "variant" | "struct" | "enum" | "union")
                        && (path.contains("{constant#")
                            || path.split("::").any(|seg| !seg.starts_with('{') && seg.contains('#')))
                    {
                        special.entry(span.as_str()).or_default().push((path.as_str(), kind.as_str()));
                    }
                }
            }
            if special.is_empty() {
                continue;
            }
            let span_key_bytes = |t0: usize, t1: usize| -> Option<String> {
                if t0 >= t1 || t1 > n_toks {
                    return None;
                }
                let (b0, b1) = (lex_lo[t0], lex_hi[t1 - 1]);
                if b0 >= base_len || b1 > base_len || b0 >= b1 {
                    return None;
                }
                let f = starts.partition_point(|&s| s <= b0).checked_sub(1)?;
                let file = p.paths[f]
                    .to_string_lossy()
                    .replace(strip.as_str(), "")
                    .replace("library/core/src/../../", "library/");
                Some(format!("{file}:{}-{}", b0 - starts[f], b1 - starts[f]))
            };
            for d in &dump.defs {
                if d.krate != c_id || d.node == NONE {
                    continue;
                }
                let want = match d.kind {
                    dk::VARIANT => "variant",
                    dk::STRUCT => "struct",
                    dk::ENUM => "enum",
                    dk::UNION => "union",
                    _ => continue,
                };
                let t0 = dump.item_start_tok(d.node) as usize;
                let t1 = tok_hi[d.node as usize] as usize;
                let found = span_key_bytes(t0, t1)
                    .and_then(|k| special.get(k.as_str()))
                    .or_else(|| {
                        (d.kind == dk::VARIANT && t0 + 1 < t1)
                            .then(|| span_key_bytes(t0, t1 - 1))
                            .flatten()
                            .and_then(|k| special.get(k.as_str()))
                    });
                if let Some(cand) = found
                    && let Some(&(path, _)) = cand.iter().find(|&&(_, k)| k == want)
                {
                    overrides.insert(d.id, path.to_string());
                }
            }
        }
    }
    dump.path_override = overrides;
    dump
}

fn ms(t: std::time::Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// Hands `&T` to the scoped workers of `prepare_world`. The world's tables live in shared-storage Metal buffers of
/// completed batches: the workers only read their host memory (and `Dump`'s path cache is behind a lock); no Metal
/// object is retained, released or encoded with from these threads.
struct Ro<'a, T: ?Sized>(&'a T);
unsafe impl<T: ?Sized> Sync for Ro<'_, T> {}
unsafe impl<T: ?Sized> Send for Ro<'_, T> {}
impl<T: ?Sized> Clone for Ro<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T: ?Sized> Copy for Ro<'_, T> {}

/// The tables only (no bodies): facts, solver world, interner, with the traits in scope of every module. Everything
/// that does not need the solver world runs on scoped threads next to `SWorld::build`: def paths, the traits in
/// scope, the interner copy, symbol texts, the file map, the impl-Trait scan and the facts the dump alone gives. The
/// serial tail's scans use `threads` threads. The traits that block `use`s bring into scope come from the body
/// records in `World::bodies`.
pub fn prepare_world(w: &World, dump: &Dump<'_>, strips: &[String], threads: usize) -> Prepared {
    tables(w, dump, strips, threads, None::<fn() -> Result<Option<BodyRes>, ()>>, NO_EARLY, None, false).0.with(None)
}

/// Where `prepare_world_tables_beside` puts the solver world and the interner as soon as they are final (with what its
/// `pick` made of them and the facts), for threads of the caller that need nothing else, while the body paths are still
/// being made: the param env table (`gpu::env::build_beside`).
pub type Early<T> = std::sync::OnceLock<(SWorld, Tcx, T)>;

/// What `tables` gets for `early` when the caller keeps the solver world and the interner in the result.
type Keep = Option<(&'static Early<()>, fn(&Facts, &SWorld))>;
const NO_EARLY: Keep = None;

/// The tables beside the full body path pass (`concorde_front::Options::defer_body_paths`): `bodies` (every body's paths)
/// runs on this thread, the one that owns the Metal context (`concorde_front::World::body_paths`), while other threads
/// build the tables, none of which needs the body records. The traits that block `use`s bring into scope
/// (`Facts::body_traits`, `Facts::block_traits`) are left for `Tables::add_body_records`, so the caller can add them
/// beside the body preparation. The solver world and the interner go into `early` (by the thread that built them, the
/// moment they are final, with `pick`'s result) instead of the result: `Tables::with` makes the `Prepared` once the
/// caller takes them back.
///
/// With `picked`, the defs and what `pick` made of them go there before the tables' serial tail (`Picked`), so that
/// `bodies` can do more beside the tail than fetch the records.
#[allow(clippy::too_many_arguments)]
pub fn prepare_world_tables_beside<E, T: Send + Sync + Clone>(
    w: &World,
    dump: &Dump<'_>,
    strips: &[String],
    threads: usize,
    bodies: impl FnOnce() -> Result<Option<BodyRes>, E>,
    early: &Early<T>,
    picked: Option<&Picked<T>>,
    pick: impl FnOnce(&Facts, &SWorld) -> T + Send,
) -> (Tables, Result<Option<BodyRes>, E>) {
    let (p, r) = tables(w, dump, strips, threads, Some(bodies), Some((early, pick)), picked, true);
    (p, r.expect("the body records were made"))
}

/// What `prepare_world_tables_beside` returns: `Prepared` without the solver world and the interner.
pub struct Tables {
    pub facts: Facts,
    pub file_of: FileMap,
    pub stats: PrepStats,
    own: Option<(SWorld, Tcx)>,
    /// `prepare_world_tables_beside`: the scope index the traits of block `use`s are found with (`add_body_records`).
    ix: Option<facts_build::ScopeIndex>,
}

impl Tables {
    /// After `prepare_world_tables_beside`: the traits in scope beyond the module's (`Facts::body_traits`) and those of
    /// block `use`s (`Facts::block_traits`) from the body records `br`.
    pub fn add_body_records(&mut self, dump: &Dump<'_>, sworld: &SWorld, br: Option<&BodyRes>) {
        let sp = concorde_cpu::trace::span("tables: block uses from the body records");
        let uses = facts_build::block_uses(br, dump);
        drop(sp);
        self.add_block_uses(dump, sworld, uses);
    }

    /// `add_body_records` with the block `use`s of the records made already (`block_uses_beside`, which needs neither
    /// the tables nor the solver world: a caller makes them while the tables are built).
    pub fn add_block_uses(&mut self, dump: &Dump<'_>, sworld: &SWorld, mut uses: BlockUses) {
        let _sp = concorde_cpu::trace::span("tables: body_traits from the body records");
        let ix = self.ix.take().expect("prepare_world_tables_beside made the scope index");
        ix.resolve_block_uses(&mut uses, dump);
        let globbed: Vec<(u32, u32)> = uses.globs.iter().map(|&(o, _, c)| (dump.defs[o as usize].module, c)).collect();
        let exported = ix.exported(&globbed);
        (self.facts.body_traits, self.facts.block_traits) = body_traits(dump, sworld, &uses, &exported);
    }
}

impl Tables {
    /// `add_body_records` on a thread of its own while this thread runs `f` (the body preparation, which needs neither
    /// the block traits nor these tables). The thread only reads `dump`'s arrays (`Ro`).
    pub fn add_body_records_beside<R>(
        &mut self,
        dump: &Dump<'_>,
        sworld: &SWorld,
        br: &BodyRes,
        f: impl FnOnce() -> R,
    ) -> R {
        let (dr, sr, br) = (Ro(dump), Ro(sworld), Ro(br));
        let me = &mut *self;
        std::thread::scope(|s| {
            let h = s.spawn(move || {
                let (dump, sworld, br) = (dr, sr, br);
                me.add_body_records(dump.0, sworld.0, Some(br.0))
            });
            let r = f();
            h.join().expect("block traits thread");
            r
        })
    }
}

impl Tables {
    /// The `Prepared` of these tables, with the solver world and the interner given back (those `tables` kept when
    /// `world` is `None`).
    pub fn with(self, world: Option<(SWorld, Tcx)>) -> Prepared {
        let (sworld, tcx) = world.or(self.own).expect("the solver world and the interner");
        Prepared {
            facts: self.facts,
            sworld,
            tcx,
            bodies: vec![],
            body_paths: vec![],
            file_of: self.file_of,
            stats: self.stats,
        }
    }
}

/// `prepare_world`, or with `later` beside the body path pass; with `early`, the solver world and the interner go there
/// (and with `picked`, the defs and `pick`'s result before the serial tail); with `records_later`, the traits of block
/// `use`s are left for `Tables::add_body_records`.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn tables<
    E,
    F: FnOnce() -> Result<Option<BodyRes>, E>,
    T: Send + Sync + Clone,
    P: FnOnce(&Facts, &SWorld) -> T + Send,
>(
    w: &World,
    dump: &Dump<'_>,
    strips: &[String],
    threads: usize,
    later: Option<F>,
    early: Option<(&Early<T>, P)>,
    picked: Option<&Picked<T>>,
    records_later: bool,
) -> (Tables, Option<Result<Option<BodyRes>, E>>) {
    use concorde_cpu::trace::span;
    if threads > 1 {
        crate::warm_pool(threads + 1);
    }
    let mut st = PrepStats::default();
    let t = std::time::Instant::now();
    let (wr, dr) = (Ro(w), Ro(dump));
    let il = &w.lowered.interner;
    let (view, pool_words) = (il.view(), il.pool_words());
    // The body records are in `World::bodies` already (else the caller adds them: `records_later`).
    let ready = !records_later;
    let globbed = |u: &facts_build::BlockUses, d: &Dump<'_>| {
        u.globs.iter().map(|&(o, _, c)| (d.defs[o as usize].module, c)).collect::<Vec<(u32, u32)>>()
    };
    let cell = early.as_ref().map(|e| e.0);
    let (facts, own, fm, made, ix_later) = std::thread::scope(|sc| {
        let paths = sc.spawn(move || {
            let dump = dr;
            let _s = span("prepare_world: def paths (beside)");
            DefPaths::build(dump.0)
        });
        let scopes = sc.spawn(move || {
            let (w, dump) = (wr, dr);
            let _s = span("prepare_world: scopes (beside)");
            let ix = facts_build::ScopeIndex::new(&w.0.resolved, dump.0);
            let scopes = ix.modules(facts_build::fn_modules(dump.0), dump.0, facts_build::preludes(dump.0));
            let mut uses = ready.then(|| facts_build::block_uses(w.0.bodies.as_ref(), dump.0));
            if let Some(u) = uses.as_mut() {
                ix.resolve_block_uses(u, dump.0);
            }
            let exported = uses.as_ref().map(|u| ix.exported(&globbed(u, dump.0)));
            (scopes, ix, uses, exported)
        });
        let tcx = sc.spawn(move || {
            let _s = span("prepare_world: interner copy (beside)");
            Tcx::from_view(view, pool_words)
        });
        let syms_fm = sc.spawn(move || {
            let w = wr;
            let _s = span("prepare_world: symbol texts + file map (beside)");
            let syms = facts_build::sym_texts(&w.0.corpus);
            let sym_of = |t: &str| syms.iter().position(|s| s == t).map_or(u32::MAX, |i| i as u32);
            let (sym_static, sym_anon) = (sym_of("static"), sym_of("_"));
            (syms, sym_static, sym_anon, file_map(w.0, strips))
        });
        let impl_s = sc.spawn(move || {
            let dump = dr;
            let _s = span("prepare_world: impl Trait sites (beside)");
            synth::impl_trait_sites(dump.0)
        });
        let bound_s = sc.spawn(move || {
            let dump = dr;
            let _s = span("prepare_world: assoc bound sites (beside)");
            synth::assoc_bound_sites(dump.0)
        });
        let input_attrs = sc.spawn(move || {
            let dump = dr;
            let _s = span("prepare_world: input attr sites (beside)");
            tail::input_attr_sites(dump.0)
        });
        let sites_atd = sc.spawn(move || {
            let (w, dump) = (wr, dr);
            let _s = span("prepare_world: async, tait, deleg, discr sites (beside)");
            (
                tail::async_sites(dump.0),
                tait::tait_sites(dump.0),
                deleg::find_sites(dump.0, &w.0.ex, &w.0.merged_old),
                anon::discriminant_sites(dump.0),
            )
        });
        let facts = sc.spawn(move || {
            let dump = dr;
            let _s = span("prepare_world: facts (beside)");
            facts_build::facts(dump.0)
        });
        let stability = sc.spawn(move || {
            let dump = dr;
            let _s = span("prepare_world: stability (beside)");
            facts_build::stability(dump.0)
        });
        let methods = sc.spawn(move || {
            let dump = dr;
            let _s = span("prepare_world: method indices (beside)");
            facts_build::method_indices(dump.0)
        });
        // The solver world and the serial tail, on this thread, or beside `later`.
        let world = move || {
            // The whole wrappers move in (a closure would capture only the fields it names).
            let (w, dump) = (wr, dr);
            let (w, dump) = (w.0, dump.0);
            // (Whatever happens before `pick`'s result is handed out, a waiter for it is released.)
            let guard = PickedGuard(picked);
            let span_b = span("prepare_world: SWorld::build");
            let mut sworld = SWorld::build(dump);
            drop(span_b);
            let span_f = span("prepare_world: wait for facts");
            let (mut facts, tuple_ctors) = facts.join().unwrap();
            let st = stability.join().unwrap();
            (facts.unstable, facts.crate_features, facts.crate_edition, facts.legacy_const) =
                (st.unstable, st.crate_features, st.crate_edition, st.legacy_const);
            drop(span_f);
            let _span = span("prepare_world: serial tail");
            let sp = span("prepare_world tail: facts_world");
            let methods = methods.join().unwrap();
            facts_build::facts_world(&mut facts, &sworld, methods);
            drop(sp);
            let sp = span("prepare_world tail: join paths, syms, tcx");
            facts.paths = paths.join().unwrap();
            let (syms, sym_static, sym_anon, fm) = syms_fm.join().unwrap();
            (facts.syms, facts.sym_static, facts.sym_anon) = (syms, sym_static, sym_anon);
            let mut tcx = tcx.join().unwrap();
            drop(sp);
            // What `pick` makes of the defs does not depend on the tail (it adds only stand-in defs of kind 0): made
            // now, and handed out with the defs as they are for work beside the tail.
            let picks = early.map(|(cell, pick)| {
                let sp = span("prepare_world: pick");
                let t = pick(&facts, &sworld);
                if let Some(c) = picked {
                    let _ = c.set(Some((sworld.defs.clone(), t.clone())));
                }
                drop(sp);
                (cell, t)
            });
            drop(guard);
            let sp = span("prepare_world tail: join sites");
            let impl_s = impl_s.join().unwrap();
            let bound_s = bound_s.join().unwrap();
            let input_attrs = input_attrs.join().unwrap();
            let (async_sites, tait_s, deleg_sites, discr_sites) = sites_atd.join().unwrap();
            drop(sp);
            // Before the constructor signatures, which read the field types.
            let sp = span("prepare_world tail: type alias impl Trait");
            tait::define_taits(dump, &w.resolved, &mut facts, &mut sworld, &mut tcx, &tait_s);
            drop(sp);
            let sp = span("prepare_world tail: ctor_sigs");
            tail::ctor_sigs(&facts, &mut sworld, &mut tcx, &tuple_ctors);
            drop(sp);
            let sp = span("prepare_world tail: synth_params");
            synth::synth_params(dump, &w.resolved, &mut facts, &mut sworld, &mut tcx, &impl_s);
            drop(sp);
            let sp = span("prepare_world tail: synth_async, synth_splat, synth_pin");
            synth::synth_async(dump, &mut facts, &mut sworld, &mut tcx, &async_sites);
            synth::synth_splat(dump, &facts, &mut sworld, &mut tcx, &input_attrs);
            pin_sig::synth_pin(dump, &facts, &mut sworld, &mut tcx);
            drop(sp);
            let sp = span("prepare_world tail: assoc_bounds");
            synth::assoc_bounds(dump, &w.resolved, &facts, &mut sworld, &mut tcx, &bound_s);
            drop(sp);
            // After the other signature passes: a delegated fn copies its callee's signature and where-clauses.
            let sp = span("prepare_world tail: fn delegation");
            deleg::synth_deleg_sites(dump, &w.resolved, &mut facts, &mut sworld, &mut tcx, &deleg_sites);
            drop(sp);
            let sp = span("prepare_world tail: anon_consts");
            facts.sig_consts =
                anon::anon_consts(dump, &w.resolved, &facts, &mut sworld, &mut tcx, &discr_sites, threads);
            drop(sp);
            // The interner every check worker, env worker and lowering shard copies: its maps are shared from here on.
            tcx.freeze();
            match picks {
                Some((cell, t)) => {
                    let _ = cell.set((sworld, tcx, t));
                    (facts, None, fm)
                }
                None => (facts, Some((sworld, tcx)), fm),
            }
        };
        let (mut facts, own, fm, made) = match later {
            None => {
                let (f, o, fm) = world();
                (f, o, fm, None)
            }
            Some(make) => {
                let h = sc.spawn(world);
                let sp = span("prepare_world: body paths on this thread");
                let made = make();
                drop(sp);
                let sp = span("prepare_world: wait for the tables");
                let (f, o, fm) = h.join().unwrap();
                drop(sp);
                (f, o, fm, Some(made))
            }
        };
        let sworld = match (&own, cell) {
            (Some((s, _)), _) => s,
            (None, Some(c)) => &c.get().expect("the tables put the solver world").0,
            (None, None) => unreachable!("the solver world is kept or put"),
        };
        let _sp = span("prepare_world tail: join scopes, body_traits");
        let (scopes, ix, uses, exported) = scopes.join().unwrap();
        if records_later {
            facts.scope_traits = scopes;
            return (facts, own, fm, made, Some(ix));
        }
        let (uses, exported) = uses.zip(exported).expect("the block uses of the world's records");
        (facts.body_traits, facts.block_traits) = body_traits(dump, sworld, &uses, &exported);
        facts.scope_traits = scopes;
        (facts, own, fm, made, None)
    });
    st.ms.push(("tables", ms(t)));
    (Tables { facts, file_of: fm, stats: st, own, ix: ix_later }, made)
}

fn file_map(w: &World, strips: &[String]) -> FileMap {
    FileMap {
        starts: w.corpus.parsed.file_start[..w.corpus.parsed.paths.len().saturating_sub(1)].to_vec(),
        names: w.corpus.parsed.paths[..w.corpus.parsed.paths.len().saturating_sub(1)]
            .iter()
            .map(|p| {
                let mut t = p.to_string_lossy().to_string();
                for s in strips {
                    t = t.replace(s.as_str(), "");
                }
                t.replace("library/core/src/../../", "library/")
            })
            .collect(),
        base_len: w.ex.src.base.len() as u32,
    }
}

/// The parts of a `World` that body preparation reads (the expander is passed separately, mutably).
#[derive(Clone, Copy)]
pub struct WorldRefs<'a> {
    pub corpus: &'a concorde_resolve::harness::Corpus,
    pub resolved: &'a concorde_resolve::Resolved,
    pub ctx: &'a concorde_gpu::MetalContext,
    /// The front's body path records (`Options::bodies`) and the expander node of every arena node.
    pub bodies: Option<&'a concorde_resolve::bodies::BodyRes>,
    pub merged_old: &'a [u32],
}

impl<'a> WorldRefs<'a> {
    pub fn of(w: &'a World) -> WorldRefs<'a> {
        WorldRefs {
            corpus: &w.corpus,
            resolved: &w.resolved,
            ctx: &w.ctx,
            bodies: w.bodies.as_ref(),
            merged_old: &w.merged_old,
        }
    }
}

/// Traits in scope beyond the module's, by def (the checker adds those of a body's def and of its parents): the traits
/// declared inside fn, const and static bodies, by the def whose body (directly) holds them; the trait of a trait impl,
/// by the impl, which is in scope in the impl's items (rustc's `current_trait_ref`: `self.0.fmt(f)` in `impl Display
/// for WrappedIndex` calls `Display::fmt` without a `use`). And the traits the `use`s of a body's blocks bring (`use core::fmt::Write;`
/// in rustc_demangle's `print_quoted_escaped_chars`), in scope in that block only: by the body's def and the block
/// (`Facts::block_traits`, onto the flat body by `records::apply`), and by every def declared inside the block (an item
/// of a block sees the block's `use`s), with its own items through the checker's walk up the parents.
#[allow(clippy::type_complexity)]
fn body_traits(
    dump: &Dump<'_>,
    w: &SWorld,
    uses: &facts_build::BlockUses,
    exported: &concorde_ty::solve_cpu::tcx::FxMap<(u32, u32), Vec<u32>>,
) -> (concorde_ty::solve_cpu::tcx::FxMap<u32, Vec<u32>>, concorde_ty::solve_cpu::tcx::FxMap<u32, Vec<(u32, u32)>>) {
    use std::collections::hash_map::Entry;
    // Pre-size for the trait impls (1.25x headroom keeps load <= ~70% and avoids ~12-15 rehashes on Bevy).
    let out_cap = w.impls.len().saturating_add(w.impls.len() >> 2);
    let mut out: concorde_ty::solve_cpu::tcx::FxMap<u32, Vec<u32>> =
        concorde_ty::solve_cpu::tcx::FxMap::with_capacity_and_hasher(out_cap, Default::default());
    let mut blocks: concorde_ty::solve_cpu::tcx::FxMap<u32, Vec<(u32, u32)>> =
        concorde_ty::solve_cpu::tcx::FxMap::with_capacity_and_hasher(
            uses.traits.len() + uses.globs.len(),
            Default::default(),
        );
    let push = |out: &mut concorde_ty::solve_cpu::tcx::FxMap<u32, Vec<u32>>, d: u32, t: u32| match out.entry(d) {
        Entry::Vacant(e) => {
            e.insert(vec![t]);
        }
        Entry::Occupied(mut e) => {
            let v = e.get_mut();
            if !v.contains(&t) {
                v.push(t);
            }
        }
    };
    // Also in a const's or static's body: displaydoc's `const _: () = { trait DisplayToDisplayDoc { .. } impl Display
    // for E { .. } }` calls `a.__displaydoc_display()` in the impl.
    let defs = dump.defs.as_slice();
    let pool = concorde_cpu::shared_pool();
    if defs.len() >= 16_384 && pool.threads() > 1 {
        const CHUNK: usize = 8192;
        let n_chunks = defs.len().div_ceil(CHUNK);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let found: std::sync::Mutex<Vec<(usize, Vec<(u32, u32)>)>> = std::sync::Mutex::new(Vec::new());
        pool.run_claimed(&|_| {
            let mut local = Vec::new();
            loop {
                let ci = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if ci >= n_chunks {
                    break;
                }
                let lo = ci * CHUNK;
                let hi = (lo + CHUNK).min(defs.len());
                let mut pairs = Vec::new();
                for d in &defs[lo..hi] {
                    if d.kind == dk::TRAIT && d.parent != NONE {
                        let p = defs[d.parent as usize];
                        if matches!(p.kind, dk::FN | dk::ASSOC_FN | dk::CONST | dk::ASSOC_CONST | dk::STATIC) {
                            pairs.push((p.id, d.id));
                        }
                    }
                }
                if !pairs.is_empty() {
                    local.push((ci, pairs));
                }
            }
            if !local.is_empty() {
                found.lock().unwrap().extend(local);
            }
        });
        let mut parts = found.into_inner().unwrap();
        parts.sort_unstable_by_key(|p| p.0);
        for (_, pairs) in parts {
            for (p_id, t_id) in pairs {
                push(&mut out, p_id, t_id);
            }
        }
    } else {
        for d in defs.iter().filter(|d| d.kind == dk::TRAIT && d.parent != NONE) {
            let p = defs[d.parent as usize];
            if matches!(p.kind, dk::FN | dk::ASSOC_FN | dk::CONST | dk::ASSOC_CONST | dk::STATIC) {
                push(&mut out, p.id, d.id);
            }
        }
    }
    let size = dump.c.parsed.ast.size.as_slice();
    let globbed = uses.globs.iter().flat_map(|&(o, b, c)| {
        exported.get(&(dump.defs[o as usize].module, c)).into_iter().flatten().map(move |&t| (o, b, t))
    });
    for (o, blk, t) in uses.traits.iter().copied().chain(globbed) {
        let v = blocks.entry(o).or_default();
        if !v.contains(&(blk, t)) {
            v.push((blk, t));
        }
        // The defs declared inside the block (defs are numbered in arena order) whose bodies the checker walks from.
        let end = blk + size[blk as usize];
        let (lo, hi) = (dump.defs.partition_point(|x| x.node <= blk), dump.defs.partition_point(|x| x.node < end));
        for d in &dump.defs[lo..hi.max(lo)] {
            if matches!(d.kind, dk::FN | dk::ASSOC_FN | dk::IMPL | dk::TRAIT | dk::CONST | dk::ASSOC_CONST | dk::STATIC)
            {
                push(&mut out, d.id, t);
            }
        }
    }
    for im in w.impls.iter().filter(|im| im.trait_def != NONE && im.def != NONE) {
        push(&mut out, im.def, im.trait_def);
    }
    (out, blocks)
}
