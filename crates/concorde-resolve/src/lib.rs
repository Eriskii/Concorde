//! GPU name resolution for Concorde: DefIds, per-module name tables, the import fixpoint, header paths.
//!
//! See `FORMAT.md` for the input and output contracts and `docs/MIDDLE.md` ("concorde-resolve") for the design.

pub mod bodies;
pub mod bound;
pub mod chained;
pub mod consts;
pub mod cpu;
mod gpu;
pub mod harness;
pub mod input;
pub mod output;
mod pipeline;
pub mod query;
pub mod reserve;
mod rounds;
mod submit;
pub mod tables;
pub mod twin;

use concorde_gpu::{LibrarySpec, MetalContext};

pub use input::{ArenaView, CrateInfo, Hygiene, ModFile, ResolveInput, WellKnown};
pub use pipeline::{
    ResolveBegun, resolve_headers, resolve_headers_begin, resolve_headers_begin_reserved, resolve_headers_with,
};
pub use tables::{Limits, Params, ResolveStats, Resolved};

const COMMON: &str = include_str!("../shaders/common.metal");
/// `GpuFuel` (fuel in time, `docs/GPU-SAFETY.md`), after the generated header and before `common.metal`.
const FUEL: &str = concorde_gpu::safety::FUEL_MSL;
/// Before `FUEL`: whole runs of `consts::cap::CHUNK`, not doubling ones (that comment says why). A source of the
/// resolver's libraries, not of `consts::msl_header`, which the type stage's header starts with.
const FIXED_RUNS: &str = "#define FUEL_FIXED_RUNS 1\n";
const TABLES: &str = include_str!("../shaders/tables.metal");
const LOOKUP: &str = include_str!("../shaders/lookup.metal");

/// A shader library: its sources (after the generated header, `FUEL_MSL` and `common.metal`) and kernels.
pub struct Lib {
    pub label: &'static str,
    pub shaders: &'static [(&'static str, &'static str)],
    pub kernels: &'static [&'static str],
}

/// Small libraries, each compiled on its own (ARCHITECTURE principle 8).
pub const LIBS: &[Lib] = &[
    Lib {
        label: "concorde-resolve/select",
        shaders: &[
            ("control.metal", include_str!("../shaders/control.metal")),
            ("select.metal", include_str!("../shaders/select.metal")),
        ],
        kernels: &["res_plan", "res_collect", "res_init", "res_arm", "res_sel_count", "res_sel_emit"],
    },
    Lib {
        label: "concorde-resolve/defs",
        shaders: &[
            ("tables.metal", TABLES),
            ("defs.metal", include_str!("../shaders/defs.metal")),
            ("conts.metal", include_str!("../shaders/conts.metal")),
            ("vis.metal", include_str!("../shaders/vis.metal")),
        ],
        kernels: &["res_classify", "res_def_scatter", "res_def_parent", "res_def_module", "res_croot", "res_def_vis"],
    },
    Lib {
        label: "concorde-resolve/entries",
        shaders: &[
            ("tables.metal", TABLES),
            ("entries.metal", include_str!("../shaders/entries.metal")),
            ("imports_prep.metal", include_str!("../shaders/imports_prep.metal")),
        ],
        kernels: &[
            "res_ent_items",
            "res_synth_entries",
            "res_ent_post",
            "res_imp_scatter",
            "res_imp_count",
            "res_imp_emit",
            "res_glob_flag",
            "res_glob_emit",
            "res_glob_seg",
            "res_zero_u2",
        ],
    },
    Lib {
        label: "concorde-resolve/imports",
        shaders: &[
            ("tables.metal", TABLES),
            ("lookup.metal", LOOKUP),
            ("imports.metal", include_str!("../shaders/imports.metal")),
        ],
        kernels: &["res_import_round", "res_import_final", "res_prelude_init"],
    },
    Lib {
        label: "concorde-resolve/paths",
        shaders: &[
            ("tables.metal", TABLES),
            ("lookup.metal", LOOKUP),
            ("paths.metal", include_str!("../shaders/paths.metal")),
        ],
        kernels: &["res_paths", "res_query"],
    },
    Lib {
        label: "concorde-resolve/bodies",
        shaders: &[
            ("tables.metal", TABLES),
            ("lookup.metal", LOOKUP),
            ("paths.metal", include_str!("../shaders/paths.metal")),
            ("scope.metal", include_str!("../shaders/scope.metal")),
            ("bodies.metal", include_str!("../shaders/bodies.metal")),
            ("heads.metal", include_str!("../shaders/heads.metal")),
        ],
        kernels: &["res_body_count", "res_body_paths", "res_body_merge", "res_head_count", "res_head_paths"],
    },
];

/// Declares every concorde-resolve library (lazily, nothing compiles yet), and the concorde-gpu primitives it uses.
pub fn register(ctx: &mut MetalContext) -> Result<(), String> {
    concorde_gpu::register_all(ctx)?;
    let header = consts::msl_header();
    for lib in LIBS {
        let mut sources: Vec<(&str, &str)> =
            vec![("header", &header), ("fixed_runs", FIXED_RUNS), ("fuel.metal", FUEL), ("common.metal", COMMON)];
        sources.extend_from_slice(lib.shaders);
        ctx.declare_libraries(&[LibrarySpec { label: lib.label, sources: &sources, kernels: lib.kernels }])?;
    }
    Ok(())
}

/// The specs `register` declares, with `'static` sources (built once and leaked), for `boot_at_start!`: the libraries
/// are compiled and their pipelines created on boot threads as soon as the device exists. `skip` leaves out labels
/// the caller never runs.
pub fn specs(skip: &[&str]) -> Vec<LibrarySpec<'static>> {
    let h: &'static str = Box::leak(consts::msl_header().into_boxed_str());
    LIBS.iter()
        .filter(|l| !skip.contains(&l.label))
        .map(|lib| {
            let mut sources: Vec<(&'static str, &'static str)> =
                vec![("header", h), ("fixed_runs", FIXED_RUNS), ("fuel.metal", FUEL), ("common.metal", COMMON)];
            sources.extend_from_slice(lib.shaders);
            LibrarySpec { label: lib.label, sources: Box::leak(sources.into_boxed_slice()), kernels: lib.kernels }
        })
        .collect()
}

/// Names of every kernel, for prewarming.
pub fn kernel_names() -> Vec<&'static str> {
    LIBS.iter().flat_map(|l| l.kernels.iter().copied()).collect()
}
