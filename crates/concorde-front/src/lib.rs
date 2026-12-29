//! The front half of the compiler in one driver path:
//!
//! ```text
//! concorde-load (CPU) -> adapt -> concorde-expand (items, then every body; CPU, bodies parsed on the GPU)
//!   -> splice + cfg_attr -> concorde-resolve -> concorde-ty (headers, impl index) -> the World
//! ```
//!
//! Macro-made items (derives, `impl_*!`, items behind `cfg_if!`/`cfg_select!`, `include!`) are ordinary nodes of the
//! arena every later stage reads. Each seam is a small adapter module (`adapt`, `splice`, `cfgattr`, `inputs`,
//! `compat`). See `FRONT.md` for what each stage needs from the others.

pub mod adapt;
pub mod bodies;
mod cfgattr;
mod chain;
mod compat;
mod deferred;
pub mod digest;
pub mod early;
mod errors;
pub mod inc_diff;
pub mod inputs;
pub mod macros;
pub mod run;
mod side;
pub mod snapshot;
pub mod splice;
mod upload;
pub mod world;
pub mod world_store;

pub use cfgattr::CfgAttrStats;
pub use concorde_load::{StdTier, TargetSpec, detect_crate_std_tier};
pub use inc_diff::{
    ChangedFnBody, FileFingerprint, IncEdit, ItemFingerprint, ModifiedFile, ReparsedBody, classify_edit,
    fingerprint_file, fingerprint_files, reparse_body_tokens,
};
pub use run::{Front, HostBack, Options, ShareOpts, Timings, run, run_shared, run_with};
pub use snapshot::{
    CrateFingerprint, FrontSnapshot, SNAPSHOT_MAGIC, SNAPSHOT_SCHEMA_VERSION, SnapshotHeader, run_from_snapshot,
    run_from_snapshot_with,
};
pub use world::{World, WorldRest};
pub use world_store::{
    CratePrefixBuilder, CratePrefixImage, ENV_NO_STORE, ENV_STORE_DIR, MappedWorldImage, RegistryCrateStamp,
    RegistryPrefixKeyInputs, StoreKey, StoreKeyInputs, WORLD_STORE_ABI_VERSION, WORLD_STORE_MAGIC,
    WORLD_STORE_VERSION, WorldStore, hash_def_path, hash_symbol_name,
};

/// Every library the front half runs, for `concorde_gpu::boot_at_start!(concorde_front::specs)`: with it the shaders are
/// compiled and the pipelines created on boot threads while the loader reads files (without it the first use of each
/// kernel creates its pipeline, about 3.5 ms of the first type-stage encode).
pub fn specs() -> Vec<concorde_gpu::LibrarySpec<'static>> {
    let mut v = concorde_gpu::all_specs();
    v.push(concorde_gpu::awake::SPEC);
    v.extend(concorde_resolve::specs(&[]));
    v.extend(concorde_ty::specs(&[]));
    v
}
