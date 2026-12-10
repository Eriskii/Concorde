//! Everything that needs the GPU front half: the std world's tables copied into owned Rust data, and the selected
//! bodies parsed, macro-expanded, flattened and name-resolved (`bodies`, batched). After preparation the Metal context
//! is not needed.

mod bodies;
mod facts_build;
pub mod flatten;
pub mod locals;
mod synth;

pub use bodies::{BodyBatch, BodySrc, QUERY_CHUNK, par_map, par_map_mut, prepare, prepare_batch, prepare_defs, why};

use crate::ast::{Body, NONE};
use crate::facts::Facts;
use concorde_front::World;
use concorde_resolve::consts::dk;
use concorde_ty::dump::{Dump, OracleItems};
use concorde_ty::solve_cpu::{Tcx, World as SWorld};
use std::collections::HashMap;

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
    let probe = Dump::new(corpus, resolved, lowered, Default::default());
    let mut overrides = HashMap::new();
    for (krate, text, strip) in items {
        let oi = OracleItems::parse(text);
        if let Some(c) = corpus.specs.iter().position(|c| c.name == *krate) {
            overrides.extend(probe.join_paths(&oi, c as u32, strip));
        }
    }
    Dump::new(corpus, resolved, lowered, overrides)
}

fn ms(t: std::time::Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// The tables only (no bodies): facts, solver world, interner, with the traits in scope of every module.
pub fn prepare_world(w: &World, dump: &Dump<'_>, strips: &[String]) -> Prepared {
    let mut st = PrepStats::default();
    let t = std::time::Instant::now();
    let sworld = SWorld::build(dump);
    let il = &w.lowered.interner;
    let mut tcx = Tcx::from_view(il.view(), il.pool_words());
    let mut sworld = sworld;
    let mut facts = facts_build::facts(dump, &sworld, &w.resolved, &w.corpus);
    ctor_sigs(&facts, &mut sworld, &mut tcx);
    synth::synth_params(dump, &w.resolved, &mut facts, &mut sworld, &mut tcx);
    st.ms.push(("tables", ms(t)));
    let t = std::time::Instant::now();
    facts_build::scope_traits_all(&mut facts, &w.resolved, &sworld, dump);
    st.ms.push(("scopes", ms(t)));
    let fm = file_map(w, strips);
    Prepared { facts, sworld, tcx, bodies: vec![], body_paths: vec![], file_of: fm, stats: st }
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
pub struct WorldRefs<'a> {
    pub corpus: &'a concorde_resolve::harness::Corpus,
    pub resolved: &'a concorde_resolve::Resolved,
    pub ctx: &'a concorde_gpu::MetalContext,
}

/// Tuple-struct and tuple-variant constructors are functions: give their defs a fn-pointer type (the solver's
/// `Fn*` builtins and `inst_sig` read `ty_of`), over the ADT's identity arguments.
fn ctor_sigs(f: &Facts, w: &mut SWorld, tcx: &mut Tcx) {
    use concorde_ty::consts::{tk, ty};
    for d in 0..w.defs.len() as u32 {
        if f.ctor[d as usize] != 1 || !matches!(w.kind(d), dk::STRUCT | dk::VARIANT) {
            continue;
        }
        let adt = if w.kind(d) == dk::VARIANT { w.parent(d) } else { d };
        let Some(params) = f.param_defs.get(&adt) else {
            if w.gen_total[adt as usize] != 0 {
                continue;
            }
            // No generics.
            let fields = f.fields.get(&d).cloned().unwrap_or_default();
            let mut l = vec![0u32];
            l.extend(fields.iter().map(|&x| w.ty_of[x as usize]));
            l.push(tcx.adt(adt, &[]));
            let lid = tcx.intern_list(&l);
            w.ty_of[d as usize] = tcx.mk(tk::FN_PTR, lid, 0);
            continue;
        };
        if f.const_params.contains_key(&adt) || params.len() != w.gen_total[adt as usize] as usize {
            continue;
        }
        let ident: Vec<u32> =
            params.iter().map(|&p| tcx.mk(tk::PARAM, f.param_index[&p], w.defs[p as usize].name)).collect();
        let fields = f.fields.get(&d).cloned().unwrap_or_default();
        let mut l = vec![0u32];
        l.extend(fields.iter().map(|&x| w.ty_of[x as usize]));
        l.push(tcx.adt(adt, &ident));
        let lid = tcx.intern_list(&l);
        w.ty_of[d as usize] = tcx.mk(tk::FN_PTR, lid, 0);
    }
    let _ = ty::UNIT;
}
