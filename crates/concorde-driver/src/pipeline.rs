//! The stages of one build, each over everything at once: the front half over the full std graph, the bodies of every
//! linked crate parsed, expanded, flattened and resolved in one batch, type-checked in one parallel batch, every
//! non-generic function lowered with the generic instances they need, then the CPU code generator.

use crate::back::back;
use crate::score::Score;
use concorde_codegen::ir::{Caps, ModuleBuf};
use concorde_cpu::trace;
use concorde_front::{Options, run_with};
use concorde_load::{LibCrate, TargetSpec, UserCrate};
use std::time::Instant;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OutputKind {
    #[default]
    Bin,
    Cdylib,
    Staticlib,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StripMode {
    #[default]
    Auto,
    Symbols,
    Debuginfo,
    None,
}

/// Single-owner `Send` transfer wrapper for moving a freshly loaded [`concorde_codegen::jit::JitImage`] from the
/// 64 MiB compilation thread back to the caller after `JoinHandle::join`.
pub struct SendJit(pub concorde_codegen::jit::JitImage);

// SAFETY: `JitImage` owns disjoint `MAP_JIT` and RW `mmap` allocations with no thread-local affinity; it is moved
// whole across a `JoinHandle::join` boundary and never accessed concurrently from multiple threads.
unsafe impl Send for SendJit {}

#[derive(Default)]
pub struct Cfg {
    pub file: String,
    /// Pre-read root source text when already read by the CLI front-end (`main.rs` / `rustc.rs`).
    pub user_src: Option<String>,
    pub out: String,
    pub target: TargetSpec,
    pub output_kind: OutputKind,
    pub sysroot: Option<String>,
    pub check_only: bool,
    pub json_errors: bool,
    pub static_pie: bool,
    pub timings: bool,
    pub dump_ir: bool,
    /// `-C panic=abort`, `-C debug-assertions`, `-C overflow-checks`, `-Z ub-checks`, `-C opt-level`, `--no-borrowck`.
    pub panic_abort: bool,
    pub debug_assertions: bool,
    pub overflow_checks: bool,
    pub ub_checks: bool,
    pub optimize: bool,
    pub opt_mode: u8,
    pub no_borrowck: bool,
    /// Wave 57 & Wave 65 optimization, storage, precompiled-pack, incremental & in-memory execution settings.
    pub superopt: bool,
    /// True when superoptimization was explicitly requested (`--superopt*` or `-O4`/`-Omax`), vs auto-enabled by `-O3`.
    pub superopt_explicit: bool,
    /// True when `--no-superopt` explicitly disabled superoptimization (including `-O3` auto tier and `-O4`).
    pub no_superopt: bool,
    pub superopt_budget_ms: Option<u64>,
    pub superopt_budget: Option<concorde_superopt::BudgetSpec>,
    pub superopt_cache: Option<std::path::PathBuf>,
    pub no_superopt_cache: bool,
    pub superopt_oracle: bool,
    pub superopt_progress: bool,
    pub superopt_stats: bool,
    pub merge_rodata: bool,
    pub compact_eh: bool,
    /// Debuginfo level from `-g` / `-C debuginfo=<0|1|2|none|limited|full>` (`0` = off, `1` = line-tables/limited, `2` = full).
    pub debuginfo: u8,
    /// Effective local symbol stripping (`-C strip=symbols|true`, `--fast`, `-Oz`, unpinned build scripts, or
    /// `CONCORDE_STRIP_SYMS`), always off for `--incremental`/`watch` and `-g`/`-C debuginfo=1|2` (unless explicitly stripped).
    pub strip_syms: bool,
    pub strip_mode: StripMode,
    pub std_pack: Option<String>,
    pub precompiled_std: bool,
    pub incremental: Option<std::path::PathBuf>,
    /// True when incremental mode was explicitly requested via `--incremental[=<dir>]` CLI flag (vs automatic
    /// `concorde cargo` dev incremental via `CONCORDE_INCREMENTAL=1` + `-C incremental=<dir>`).
    pub incremental_explicit: bool,
    /// Stateless function/SCC-level incremental `-O3` optimization cache directory (`--inc-opt[=<dir>]`, `P1-1B`).
    pub inc_opt: Option<std::path::PathBuf>,
    /// Portable hardware-PMU AutoFDO `.ccprof` profile path (`--pgo-profile <path>`, `P2-1`).
    pub pgo_profile: Option<std::path::PathBuf>,
    pub in_memory: bool,
    /// Stub user-crate failures too and always print the scoreboard (`concorde scoreboard`).
    pub keep_going: bool,
    pub edition: u16,
    pub cfgs: Vec<String>,
    /// Extra target features explicitly enabled (`+feat`) or disabled (`-feat`) via `-C target-feature=...`.
    pub target_features_on: Vec<String>,
    pub target_features_off: Vec<String>,
    /// `--test` (`Some(true)` with `-Z panic-abort-tests`).
    pub test: Option<bool>,
    pub lib_dirs: Vec<String>,
    pub libs: Vec<String>,
    pub framework_dirs: Vec<String>,
    pub frameworks: Vec<String>,
    pub externs: Vec<(String, Option<String>)>,
    pub crate_name: Option<String>,
    pub crate_type: Option<String>,
    pub out_dir: Option<String>,
    pub env_set: Vec<(String, String)>,
    pub remap: Vec<(String, String)>,
    pub remap_scope: Option<String>,
    pub metadata: Vec<String>,
    pub threads: usize,
    /// Unpinned Cargo `build_script_build` (caps threads/shards and releases GPU lock after `front`).
    pub build_script: bool,
    /// `-Z force-unstable-if-unmarked` (sysroot/rustc bootstrap build marker).
    pub force_unstable_if_unmarked: bool,
    pub pm_host: bool,
    pub pm_decls: Option<std::sync::mpsc::Sender<Vec<(u32, concorde_expand::procmacro::PmDecl)>>>,
    /// Output sink for `--in-memory` (`concorde run --in-memory` / `concorde watch --in-memory`, 0 disk writes).
    pub jit_out: Option<std::sync::Arc<std::sync::Mutex<Option<SendJit>>>>,
    /// Output sink for `--incremental` cold builds (`compile_with_patch_map` sidecar).
    pub patch_map_out: Option<std::sync::Arc<std::sync::Mutex<Option<concorde_codegen::patch::PatchMap>>>>,
    /// Resident incremental capture sink (`watch --in-memory` & `--incremental` cold builds; `None` on cold defaults).
    pub inc_capture_out: Option<std::sync::Arc<std::sync::Mutex<Option<crate::inc_patch::SendIncCapture>>>>,
    /// Lightweight incremental capture sink for `check_only` (`concorde cargo check` / `concorde check --incremental`).
    pub check_inc_out: Option<std::sync::Arc<std::sync::Mutex<Option<crate::inc_patch::CheckIncCapture>>>>,
}

impl Cfg {
    /// `path` as `file!` and panic locations show it after `--remap-path-prefix` (when scope includes macros).
    pub fn shown_path(&self, path: &str) -> String {
        let in_scope =
            self.remap_scope.as_deref().is_none_or(|s| s.split(',').any(|x| matches!(x.trim(), "macro" | "all")));
        if in_scope && let Some((from, to)) = self.remap.iter().rev().find(|(f, _)| path.starts_with(f.as_str())) {
            return format!("{to}{}", &path[from.len()..]);
        }
        path.to_string()
    }

    /// The crate's `--cfg`s plus the cfgs its codegen options imply.
    pub fn user_cfgs(&self) -> Vec<String> {
        let flags = [
            (self.panic_abort, "panic=abort"),
            (self.debug_assertions, "debug_assertions"),
            (self.overflow_checks, "overflow_checks"),
            (self.ub_checks, "ub_checks"),
            (self.crate_type.as_deref() == Some("proc-macro"), "proc_macro"),
        ];
        let mut out: Vec<String> = self
            .cfgs
            .iter()
            .cloned()
            .chain(flags.into_iter().filter(|f| f.0).map(|f| f.1.to_string()))
            .collect();
        if self.static_pie && !self.target_features_on.iter().any(|f| f == "crt-static") {
            let kv = "target_feature=crt-static";
            if !out.iter().any(|c| c == kv) {
                out.push(kv.to_string());
            }
        }
        for feat in &self.target_features_on {
            let kv = format!("target_feature={feat}");
            if !out.iter().any(|c| c == &kv) {
                out.push(kv);
            }
        }
        out
    }
}

pub(crate) fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// Phase B of lowering runs in at most this many shards, one per thread.
pub(crate) const LOWER_SHARDS: usize = 16;

/// The build of a proc-macro host (`pm.rs`): its stages, with what failed to compile reported.
/// `host_graph`, when pre-sliced from the parent build's graph, avoids redundant manifest disk I/O.
pub fn build_host(cfg: &Cfg, host_graph: Option<crate::libs::Graph>, t0: Instant) -> Result<Vec<std::path::PathBuf>, String> {
    let mut sc = Score { threads: cfg.threads, ..Default::default() };
    let r = stages(cfg, host_graph, t0, &mut sc).map(|(files, _)| files);
    crate::codegen::join_unlinks();
    sc.total_ms = ms(t0);
    host_report(cfg, &sc, r.as_ref().err());
    r
}

/// The end of a macro host's build: its scoreboard (`CONCORDE_PM_TIMINGS`), else a warning when some of the functions
/// it reaches failed to compile.
pub(crate) fn host_report(cfg: &Cfg, sc: &Score, err: Option<&String>) {
    if cfg.timings {
        sc.print(&cfg.file, err);
    } else if let Some(msg) = sc.reach_stub_warning(true) {
        eprintln!("{msg}");
    }
}

/// Whether `CONCORDE_ALLOW_STUBS=1` explicitly allows emitting trapping stubs for reachable lowering/codegen failures.
fn allow_stubs_env() -> bool {
    std::env::var_os("CONCORDE_ALLOW_STUBS").as_deref() == Some(std::ffi::OsStr::new("1"))
}

fn should_fail_on_reach_stubs(reach_stubs: usize, keep_going: bool, pm_host: bool, allow_stubs: bool) -> bool {
    reach_stubs > 0 && !keep_going && !pm_host && !allow_stubs
}

/// Builds the program `cfg` names; returns the source files its own crate read (its dep-info).
pub fn build(cfg: &Cfg, t0: Instant) -> Result<Vec<std::path::PathBuf>, String> {
    let mut sc = Score { threads: cfg.threads, ..Default::default() };
    // Incremental No-Op & BodyOnly fast-fail path (`< 3 ms`): strictly skipped on cold compiles (`incremental: None`).
    if cfg.incremental.is_some()
        && let Some((files, label)) = crate::inc::try_incremental_fast_path(cfg)?
    {
        sc.stage(label, ms(t0));
        sc.total_ms = ms(t0);
        if cfg.timings {
            sc.print(&cfg.file, None);
        }
        return Ok(files);
    }
    // Global immutable Cargo registry `build_script_build` cache (`<store>/bs/`, `< 2 ms` via APFS clonefile,
    // zero Metal GPU boot, bypassed cleanly by `CONCORDE_NO_STORE=1`).
    let bs_store_miss_key = match crate::store::lookup_build_script_store(cfg) {
        crate::store::BuildScriptLookup::Hit(files) => {
            sc.stage("build script store hit (<store>/bs/, APFS clonefile) [cpu]", ms(t0));
            sc.total_ms = ms(t0);
            if cfg.timings {
                sc.print(&cfg.file, None);
            }
            return Ok(files);
        }
        crate::store::BuildScriptLookup::Miss(key) => Some(key),
        crate::store::BuildScriptLookup::NotEligible => None,
    };
    // Open the Metal shader boot gate immediately on cold builds or cache misses (idempotent if already open).
    concorde_gpu::boot::main_entered();
    let mut tracked_inputs = Vec::new();
    let mut r = stages(cfg, None, t0, &mut sc).map(|(files, tracked)| {
        tracked_inputs = tracked;
        files
    });
    crate::codegen::join_unlinks();
    if r.is_ok() && should_fail_on_reach_stubs(sc.reach_user_stubs, cfg.keep_going, cfg.pm_host, allow_stubs_env()) {
        if !cfg.out.is_empty() && !cfg.check_only {
            let _ = std::fs::remove_file(&cfg.out);
        }
        r = Err(sc.reach_stub_error().unwrap_or_else(|| "reachable user functions failed to compile".into()));
    }
    if let (Ok(files), Some(bs_key)) = (&r, bs_store_miss_key)
        && sc.reach_user_stubs == 0
    {
        crate::store::publish_build_script_store(bs_key, std::path::Path::new(&cfg.out), files);
    }
    if let Ok(files) = &r
        && cfg.incremental.is_some()
        && !cfg.pm_host
        && !cfg.in_memory
    {
        if tracked_inputs.is_empty() {
            tracked_inputs = files.clone();
        }
        if cfg.check_only {
            let cap = cfg
                .check_inc_out
                .as_ref()
                .and_then(|s| s.lock().unwrap_or_else(|e| e.into_inner()).take());
            if let Err(e) = crate::inc::record_check_success(cfg, &tracked_inputs, files, cap.as_ref())
                && cfg.timings
            {
                eprintln!("[incremental] record_check_success skipped: {e}");
            }
            // One-shot CLI exit (`!cfg.pm_host && !cfg.in_memory`): skip synchronous `CheckIncCapture` drop.
            std::mem::forget(cap);
        } else if !cfg.out.is_empty() {
            let cap = cfg
                .inc_capture_out
                .as_ref()
                .and_then(|s| s.lock().unwrap_or_else(|e| e.into_inner()).take())
                .map(|s| s.0);
            let pm = cfg.patch_map_out.as_ref().and_then(|s| s.lock().unwrap_or_else(|e| e.into_inner()).take());
            if let Err(e) = crate::inc::record_success_with_capture(cfg, &tracked_inputs, files, cap.as_ref(), pm.as_ref())
                && cfg.timings
            {
                eprintln!("[incremental] record_success skipped: {e}");
            }
            // One-shot CLI exit (`!cfg.pm_host && !cfg.in_memory`): tear down proc-macro child cleanly, then skip
            // synchronous single-threaded drop of `IncCapture` (`~200-300 ms` on `rustc`).
            if let Some(mut cap) = cap {
                drop(cap.world.ex.pm.take());
                std::mem::forget((cap, pm));
            }
        }
    }
    sc.total_ms = ms(t0);
    if cfg.superopt_stats && !cfg.superopt {
        sc.notes.push("note: --superopt-stats has no effect without -O3, -O4/-Omax, or --superopt".into());
    }
    let lock = concorde_gpu::lock_wait_ms();
    if lock > 0.0 {
        sc.notes.push(format!("GPU lock: waited {lock:.1} ms for another process's GPU work (in the total)"));
    }
    if cfg.timings || (cfg.keep_going && r.is_err()) {
        sc.print(&cfg.file, r.as_ref().err());
    } else if r.is_ok()
        && let Some(msg) = sc.reach_stub_warning(false)
    {
        eprintln!("{msg}");
    }
    r
}

/// What the stages of a build need of its crates besides `Cfg`: the user crate's root as found and as named, its
/// crate name, and the library crates the build links (by their index in the front's `Options::libs`).
pub(crate) struct Crates<'a> {
    pub abs: std::path::PathBuf,
    pub shown: String,
    pub name: String,
    /// `<sysroot>/lib/rustlib/src/rust/`, stripped from std's paths.
    pub strip: String,
    pub libs: Vec<(usize, &'a crate::libs::Manifest)>,
    /// Per entry in `libs` (empty when none): whether this crate belongs solely to a proc-macro host (never linked by
    /// the target user program) and may lower with `overflow_checks = false, optimize = true` inside a shared world.
    pub host_only_libs: Vec<bool>,
}

/// The front's options for the user crate `cr` and the libraries `libs` (with their dependencies, by index in
/// `libs`), and `user_externs` (the user crate's dependencies among them).
pub(crate) fn front_options(
    cfg: &Cfg,
    cr: &Crates<'_>,
    user_src: &str,
    libs: &[(&crate::libs::Manifest, Vec<(String, usize)>)],
    user_externs: Vec<(String, usize)>,
) -> Options {
    let library = format!("{}library", cr.strip);
    let mut opts = Options::new(&library);
    opts.target = cfg.target;
    // Everything: `core_arch` and `core_simd` are compiled like the rest; every body is parsed, expanded and resolved
    // in the front (`Options::bodies`).
    opts.lazy = false;
    opts.bodies = true;

    // Every body's paths are made on this thread beside the tables (`tables.rs`), not in the front, which still
    // resolves what collect needs (its header pass).
    opts.defer_body_paths = true;
    let user_cfgs: Vec<String> =
        cfg.user_cfgs().into_iter().chain(cfg.test.is_some().then(|| "test".to_string())).collect();
    opts.user = Some(UserCrate {
        name: cr.name.clone(),
        root: cr.abs.clone(),
        edition: cfg.edition,
        // rustc's `debug_assertions`, `overflow_checks` and `ub_checks`, one by one.
        debug: false,
        features: vec![],
        // `--test` sets cfg `test` for the user crate only (not for the libraries it links).
        cfgs: user_cfgs.clone(),
    });
    // The root as `file!` and `Location`s show it: as named here, after `--remap-path-prefix`.
    opts.user_given = Some(cr.shown.clone());
    opts.libs = libs
        .iter()
        .map(|(m, deps)| LibCrate {
            krate: UserCrate {
                name: m.name.clone(),
                root: m.root.clone(),
                edition: m.edition,
                debug: false,
                features: vec![],
                cfgs: m.cfgs.clone(),
            },
            externs: deps.clone(),
            env: m.env.clone(),
        })
        .collect();
    opts.libs_given = libs.iter().map(|(m, _)| m.given.clone()).collect();
    opts.user_externs = user_externs;
    if cfg.target.no_std_only {
        opts.test = false;
        opts.proc_macro = false;
    } else {
        let mut has_test = cfg.test.is_some();
        let mut has_pm = cfg.crate_type.as_deref() == Some("proc-macro");
        for (m, _) in libs {
            if has_test && has_pm {
                break;
            }
            let (t, pm) = m.sysroot_externs.unwrap_or_else(|| {
                std::fs::read_to_string(&m.root)
                    .map_or((false, false), |s| crate::libs::sysroot_extern_flags_active(&s, &m.cfgs, cfg.target))
            });
            has_test |= t;
            has_pm |= pm;
        }
        if !has_test || !has_pm {
            let (ut, upm) = crate::modwalk::scan_sysroot_externs_with_cfgs(
                &cr.abs,
                user_src,
                cfg.test.is_some(),
                &user_cfgs,
                cfg.target,
                !has_test,
                !has_pm,
            );
            has_test |= ut;
            has_pm |= upm;
        }
        opts.test = has_test;
        opts.proc_macro = has_pm;
    }
    opts.harness = cfg.test.map(|abort_tests| abort_tests && cfg.panic_abort);
    opts.std_tier = select_std_tier(
        cfg,
        &cr.abs,
        user_src,
        &user_cfgs,
        libs,
        opts.test,
        opts.proc_macro,
        opts.harness.is_some(),
    );
    opts
}

/// Conservatively selects the minimal [`concorde_front::StdTier`] (`CoreOnly` / `CoreAlloc` / `FullStd`) for a build
/// (`FTLC #8` tiered `STD_GRAPH`):
/// - Returns `FullStd` immediately on `--test`, `proc-macro`, `pm_host`, any library requiring `FullStd` (or legacy
///   manifest without `std-tier`), or any crate without active `#![no_std]`.
/// - For `#![no_std]` crates (`check`, `lib`/`cdylib`/`staticlib`, `no_std_only` targets, or `#![no_std]` binaries
///   defining `#[panic_handler]`), selects `CoreOnly` or `CoreAlloc` to drop up to 18–19 unused stdlib crates on
///   cold `-O0` builds too!
pub(crate) fn select_std_tier(
    cfg: &Cfg,
    root: &std::path::Path,
    user_src: &str,
    user_cfgs: &[String],
    libs: &[(&crate::libs::Manifest, Vec<(String, usize)>)],
    has_test: bool,
    has_pm: bool,
    has_harness: bool,
) -> concorde_front::StdTier {
    use concorde_front::StdTier;
    if has_test || has_pm || has_harness || cfg.pm_host {
        return StdTier::FullStd;
    }
    let mut lib_tier = StdTier::CoreOnly;
    for (m, _) in libs {
        let lt = m.std_tier.unwrap_or(StdTier::FullStd);
        lib_tier = lib_tier.max(lt);
        if lib_tier == StdTier::FullStd {
            return StdTier::FullStd;
        }
    }
    let features = crate::libs::features_of_cfgs(user_cfgs);
    let need_panic = !cfg.check_only && cfg.output_kind == OutputKind::Bin && !cfg.target.no_std_only;
    let (user_tier, has_panic) = crate::modwalk::scan_crate_std_tier_and_panic(
        root,
        user_src,
        cfg.test.is_some(),
        &features,
        user_cfgs,
        need_panic,
    );
    let tier = user_tier.max(lib_tier);
    if tier == StdTier::FullStd {
        return StdTier::FullStd;
    }
    if need_panic && !has_panic {
        return StdTier::FullStd;
    }
    tier
}

fn stages(
    cfg: &Cfg,
    host_graph: Option<crate::libs::Graph>,
    t0: Instant,
    sc: &mut Score,
) -> Result<(Vec<std::path::PathBuf>, Vec<std::path::PathBuf>), String> {
    let (_, strip) = crate::sysroot::library_paths(cfg.sysroot.as_deref())?;
    let abs = std::fs::canonicalize(&cfg.file).map_err(|e| format!("{}: {e}", cfg.file))?;
    // rustc's default crate name: the file stem with `-` as `_` (`type_name`, `module_path!` show it), unless
    // `--crate-name` or `#![crate_name]` says otherwise.
    let owned_src;
    let user_src: &str = match cfg.user_src.as_deref() {
        Some(s) => s,
        None => {
            owned_src = std::fs::read_to_string(&abs).unwrap_or_default();
            &owned_src
        }
    };
    let name = crate::libs::crate_name(&abs, user_src, cfg.crate_name.as_deref());
    // The library crates it names, each compiled from source here like the std graph (`libs.rs`).
    let mut graph = match host_graph {
        Some(g) => g,
        None => crate::libs::graph(&abs, Some(user_src), cfg)?,
    };
    // Proc-macro crates whose macros this build uses (in a host's build, not the ones it serves): their macro host and
    // this build share one world (`pm/share.rs`), compiled in this process; or (what the shared world does not
    // support) the host is built on a thread of its own and started, each proc-macro crate becomes a stub crate here as
    // soon as the host's build has listed the macros, and this build runs beside the host's (`pm/mod.rs`).
    let used = crate::pm::used(&graph, cfg.pm_host)?;
    let shown = cfg.shown_path(&cfg.file);
    if !used.is_empty() && !cfg.pm_host {
        let cr = Crates {
            abs: abs.clone(),
            shown: shown.clone(),
            name: name.clone(),
            strip: strip.clone(),
            libs: vec![],
            host_only_libs: vec![],
        };
        if let Some(files) = crate::pm::share::build(cfg, t0, sc, cr, user_src, &graph, &used)? {
            return Ok(files);
        }
    }
    let store_prefix_active = crate::store::store_prefix_eligible_pre(cfg, &graph);
    let orig_pm_keys = if store_prefix_active && !used.is_empty() && !cfg.pm_host {
        crate::store::capture_orig_pm_keys(cfg, &graph, &used)
    } else {
        crate::store::OrigPmKeys::default()
    };
    let mut pm = if !used.is_empty() {
        let span = trace::span("proc-macro host: wait for its macro list");
        let p = crate::pm::prepare(cfg, &abs, &mut graph, &used, t0)?;
        drop(span);
        sc.stage("proc-macro host: its build's macro list (then this build starts beside it)", p.list_ms);
        Some(p)
    } else {
        None
    };
    // On giant multi-hundred-crate apps (`>= 250` libs, e.g. `makima` / Bevy) or `<= 16 GiB` laptops (`>= 120` libs),
    // finish the in-process proc-macro host build and reclaim its freed pages BEFORE running the main `front` pass so
    // the two multi-GiB builds never stack peak RSS / Metal scratch on top of each other.
    let serialized_pm = if !cfg.pm_host
        && should_serialize_pm_host(graph.libs.len(), concorde_cpu::is_low_memory())
        && let Some(p) = pm.as_ref()
    {
        let waited = p.wait()?;
        concorde_cpu::purge_alloc_caches();
        concorde_cpu::purge_page_cache();
        Some(waited)
    } else {
        None
    };
    let immutable_prefix = if store_prefix_active {
        let pm_crates: &mut [(usize, Vec<concorde_expand::procmacro::PmDecl>)] =
            pm.as_mut().map_or(&mut [], |p| p.setup.crates.as_mut_slice());
        Some(crate::store::partition_immutable_prefix(cfg, &mut graph, &orig_pm_keys, pm_crates))
    } else {
        None
    };
    crate::store::debug_log_crate_keys(cfg, &graph);
    let libs: Vec<(&crate::libs::Manifest, Vec<(String, usize)>)> =
        graph.libs.iter().zip(&graph.deps).map(|(m, d)| (m, d.clone())).collect();
    let cr = Crates { abs, shown, name, strip, libs: graph.libs.iter().enumerate().collect(), host_only_libs: vec![] };
    let mut opts = front_options(cfg, &cr, user_src, &libs, graph.user.clone());
    opts.pm = pm.as_ref().map(|p| p.setup.clone());
    if opts.pm.is_some() || cfg.pm_host {
        opts.std_tier = concorde_front::StdTier::FullStd;
    }
    // With `eager_own_only` (`use_on_demand` binary builds AND `concorde check` / `concorde cargo check`), the front
    // leaves std's pure-expression fn bodies unparsed (`OnDemand` parses one when lowering first reaches it, and
    // `check_only` never checks std fn bodies); `CONCORDE_LAZY_STD_BODIES=0` parses every body up front.
    opts.lazy_std_bodies = crate::back::eager_own_only(cfg, false, false)
        && std::env::var_os("CONCORDE_LAZY_STD_BODIES").is_none_or(|v| v != "0");
    if cfg.pm_host {
        opts.proc_macro = true;
        // The crates it serves, in the order its root lists them (the stubs of a host of its own are not).
        opts.pm_host_crates = graph.user.iter().map(|d| d.1).filter(|&i| crate::pm::is_pm(&graph.libs[i])).collect();
        opts.pm_decls = cfg.pm_decls.clone();
    }
    let t = Instant::now();
    let span = trace::span("front");
    let skip_preflat = crate::back::eager_own_only(cfg, false, false);
    let sj = side_job(cfg.threads, !skip_preflat);
    let mut used_std_pack: Option<std::path::PathBuf> = None;
    let mut tw_ctx: Option<crate::store::TypeWorldCtx> = None;
    let (mut front, side) = if let Some((snap, pack_path, tw)) =
        crate::inc::load_front_snapshot_with_prefix(cfg, &opts, immutable_prefix.as_ref())
    {
        used_std_pack = Some(pack_path);
        tw_ctx = tw;
        let p = snap.header.prefix_lib_count as usize;
        let extra = opts.libs.get(p..).unwrap_or(&[]);
        let res = concorde_front::run_from_snapshot_with(&snap, extra, &opts, t0, |ex| sj(ex, None))?;
        drop(span);
        let label = if p > 0 {
            "front (from .ccw registry prefix + user) [cpu+gpu]"
        } else {
            "front (from .cpack snapshot + user) [cpu+gpu]"
        };
        sc.stage(label, ms(t));
        res
    } else {
        let res = run_with(&opts, t0, |ex| sj(ex, None))?;
        drop(span);
        sc.stage("front (load..collect, full graph) [cpu+gpu]", ms(t));
        res
    };
    // Proc-macro expansion is complete once `front` finishes: check the host build's status, drop the expander's
    // `PmSetup` handle, and reap all host child processes + remove `/tmp/concorde-pm-*` concurrently beside `back()`.
    let pm_cleanup = if let Some(p) = pm.take() {
        let (host_ms, waited) = match serialized_pm {
            Some(pair) => pair,
            None => p.wait()?,
        };
        sc.stage("proc-macro host: build (std graph, proc_macro, the macro crates) and start, beside", host_ms);
        sc.stage_sub("of which the front's invocations waited for it", p.front_wait_ms());
        sc.stage_sub("of which this build waited for it after its front", waited);
        sc.stage_sub("the GPU lock's wait (another process held it), in both", concorde_gpu::lock_wait_ms());
        drop(front.ex.pm.take());
        drop(opts.pm.take());
        std::thread::Builder::new().name("pm-cleanup".into()).spawn(move || drop(p)).ok()
    } else {
        None
    };
    let res = back(cfg, sc, &cr, front, side, None, None, tw_ctx.as_ref()).map(|mut b| {
        if let Some(pack) = used_std_pack
            && !b.tracked_inputs.is_empty()
        {
            b.tracked_inputs.push(pack);
        }
        (b.user_files, b.tracked_inputs)
    });
    if let Some(h) = pm_cleanup {
        let _ = h.join();
    }
    res
}

/// What the front's side job makes (`side_job`): the bodies flattened ahead, and the item nodes by token.
pub(crate) type Side = (Option<concorde_check::prep::preflat::PreFlat>, concorde_cpu::FxMap<u32, u32>);

/// The front's side job: every body flattened while the front's last stages run (`concorde_check::prep::preflat`; with
/// `from`, those of the crates from that expander id on), and the item nodes by token on a thread of its own beside the
/// flattening (the side job must end before collect: the two one after the other ended 3-7 ms before it). Without
/// `preflat` (the eager check covers only the program's own crates: `back::eager_own_only`) only the item nodes.
pub(crate) fn side_job(
    threads: usize,
    preflat: bool,
) -> impl Fn(&concorde_expand::driver::Expander, Option<u16>) -> Side + Sync {
    move |ex, from| {
        if !preflat {
            let _s = trace::span("item nodes by token (beside the front)");
            return (None, concorde_check::prep::items_by_tok(ex));
        }
        std::thread::scope(|s| {
            let items = s.spawn(|| {
                let _s = trace::span("item nodes by token (beside the front)");
                concorde_check::prep::items_by_tok(ex)
            });
            let s = trace::span("flatten ahead (beside the front)");
            let pre = concorde_check::prep::preflat::enabled()
                .then(|| concorde_check::prep::preflat::PreFlat::build_from(ex, threads, from));
            drop(s);
            (pre, items.join().expect("item nodes thread"))
        })
    }
}

/// The default capacity of the module lowering merges into (medium-large crate graphs).
pub(crate) const LOWER_CAPS: Caps = Caps { ops: 1 << 25, funcs: 1 << 20, blocks: 1 << 23 };

/// Right-sized merged `ModuleBuf` capacities for a build with `n_roots` non-generic roots and `n_defs` total body defs
/// (`build_script == true` uses a lean `17.25 MiB` reachability-only tier for `<= 75k` body defs, cutting Metal buffer
/// allocations `2x–4x` across 30 concurrent Cargo `build.rs` processes with `~15x–25x` headroom).
pub(crate) fn lower_caps_for_build(n_roots: usize, n_defs: usize, build_script: bool) -> Caps {
    if build_script && n_roots == 0 && n_defs <= 75_000 {
        return Caps { ops: 1 << 20, funcs: 1 << 16, blocks: 1 << 18 };
    }
    lower_caps_for(n_roots, n_defs)
}

/// Whether to wait for the in-process proc-macro host build to finish and reclaim its memory BEFORE starting the
/// target crate's `front` pass: prevents `2.5–3.3 GiB` of concurrent `pm_host` + `front` RSS overlap on giant apps
/// (`>= 250` libs, e.g. `makima` / Bevy) and `<= 16 GiB` laptops (`>= 120` libs), while keeping normal & `rustc-main`
/// builds on `>= 32 GiB` hosts 100% overlapped.
#[inline]
pub(crate) fn should_serialize_pm_host(n_libs: usize, low_mem: bool) -> bool {
    n_libs >= 250 || (low_mem && n_libs >= 120)
}

/// Right-sized merged `ModuleBuf` capacities for a build with `n_roots` non-generic roots and `n_defs` total body defs:
/// keeps reachability-only (`n_roots == 0`) builds lean (`34 MiB` on `std`/`hello`, `68 MiB` on
/// `regex`/`tokio`/`rkyv`/`serde_derive`, capped at `LOWER_CAPS` (`1 << 25` ops) since `grow_ir` expands smoothly by
/// `1.5×` on demand instead of pre-allocating a `2.15 GiB` `1 << 27` Metal buffer on 300+ crate apps!).
pub(crate) fn lower_caps_for(n_roots: usize, n_defs: usize) -> Caps {
    if n_roots == 0 {
        if n_defs <= 58_000 {
            Caps { ops: 1 << 21, funcs: 1 << 16, blocks: 1 << 19 }
        } else if n_defs <= 100_000 {
            Caps { ops: 1 << 22, funcs: 1 << 17, blocks: 1 << 20 }
        } else if n_defs <= 180_000 {
            Caps { ops: 1 << 24, funcs: 1 << 19, blocks: 1 << 22 }
        } else {
            LOWER_CAPS
        }
    } else if n_defs <= 70_000 && n_roots <= 48_000 {
        Caps { ops: 1 << 23, funcs: 1 << 18, blocks: 1 << 21 }
    } else if n_defs <= 150_000 && n_roots <= 110_000 {
        Caps { ops: 1 << 24, funcs: 1 << 19, blocks: 1 << 22 }
    } else if n_defs <= 260_000 && n_roots <= 200_000 {
        LOWER_CAPS
    } else {
        Caps { ops: 1 << 26, funcs: 1 << 20, blocks: 1 << 23 }
    }
}

/// Lowering's module, and its shards' modules and const evaluation scratch (`concorde_lower::Ahead`), made on the
/// driver thread (which holds the Metal context) while the check runs on its own. Empty when the check did not run
/// beside.
#[derive(Default)]
pub(crate) struct Ahead {
    pub module: Option<ModuleBuf>,
    pub lower: Option<concorde_lower::Ahead>,
}

impl Ahead {
    /// `n_roots` sizes the shards' modules, `cap_roots` + `n_body_defs` + `build_script` the merged module
    /// (`lower_caps_for_build`), and `n_world_defs` (all solver defs) the reachability-only shard tiers
    /// (`concorde_lower::Ahead::make_for_world`).
    pub(crate) fn make_for(
        ctx: &concorde_gpu::MetalContext,
        threads: usize,
        n_roots: usize,
        cap_roots: usize,
        n_body_defs: usize,
        n_world_defs: usize,
        build_script: bool,
    ) -> Ahead {
        let span = trace::span("lowering's module (beside the check)");
        let module = ModuleBuf::new(ctx, lower_caps_for_build(cap_roots, n_body_defs, build_script)).ok();
        drop(span);
        Ahead {
            module,
            lower: Some(concorde_lower::Ahead::make_for_world(
                ctx,
                LOWER_SHARDS.min(threads),
                n_roots,
                n_world_defs,
            )),
        }
    }
}

/// The crate index of each of the library crates `libs` (by their index in `LoadOptions::libs`, after the std graph)
/// among the crates the front kept (those with a loaded root; an empty root file has none).
pub(crate) fn lib_crates(ld: &concorde_load::Loaded, libs: &[(usize, &crate::libs::Manifest)]) -> Vec<Option<u32>> {
    let loaded =
        |c: &concorde_load::output::CrateRow| c.root_file != u32::MAX && ld.file_node[c.root_file as usize] != u32::MAX;
    let n_std = concorde_load::graph::STD_GRAPH.len();
    let mut rank = Vec::with_capacity(ld.crates.len());
    let mut count = 0u32;
    for c in &ld.crates {
        if loaded(c) {
            rank.push(Some(count));
            count += 1;
        } else {
            rank.push(None);
        }
    }
    libs.iter().map(|&(i, _)| rank.get(n_std + i).copied().flatten()).collect()
}

/// The crate index of the user crate: the last one the loader added.
pub(crate) fn user_crate(dump: &concorde_ty::dump::Dump<'_>) -> Result<u32, String> {
    let n = dump.c.specs.len();
    if n == 0 {
        return Err("no crates".into());
    }
    Ok(n as u32 - 1)
}

/// Source files of the user crate (the loader's last crate): what its dep-info lists.
pub(crate) fn user_files(ld: &concorde_load::Loaded) -> Vec<std::path::PathBuf> {
    let last = ld.crates.len().saturating_sub(1);
    let files = ld.files.iter().filter(|f| f.crate_id as usize == last).map(|f| f.path.clone());
    let data =
        ld.data.iter().filter(|d| ld.files.get(d.includer as usize).is_some_and(|f| f.crate_id as usize == last));
    files.chain(data.map(|d| d.path.clone())).collect()
}

/// Whether `p` lives inside an ephemeral `concorde-pm-*` proc-macro scratch directory deleted before `build()` ends.
pub(crate) fn is_ephemeral_pm_path(p: &std::path::Path) -> bool {
    p.components().any(|c| c.as_os_str().to_str().is_some_and(|s| s.starts_with("concorde-pm-")))
}

/// Derives a crate-relative Rust module path (`""` for crate root, `"foo::bar"` for `src/foo/bar.rs` or
/// `src/foo/bar/mod.rs`) for `IncDiff` fingerprinting.
pub(crate) fn mod_path_of_file(root: &std::path::Path, file: &std::path::Path) -> String {
    if file == root {
        return String::new();
    }
    let Some(base) = root.parent() else {
        return String::new();
    };
    let Ok(rel) = file.strip_prefix(base) else {
        return String::new();
    };
    let mut parts: Vec<String> = rel
        .components()
        .filter_map(|c| c.as_os_str().to_str().map(str::to_string))
        .collect();
    if let Some(last) = parts.last_mut()
        && let Some(stem) = last.strip_suffix(".rs")
    {
        *last = stem.to_string();
    }
    if parts.last().is_some_and(|s| s == "mod") {
        parts.pop();
    }
    parts.join("::")
}

/// Every non-sysroot persistent source/data file loaded in this build plus explicit `--extern` paths (for
/// `--incremental`), excluding ephemeral `concorde-pm-*` scratch files (`host.rs`, `stub_*.rs`) deleted on exit.
pub(crate) fn tracked_inputs(ld: &concorde_load::Loaded, cfg: &Cfg) -> Vec<std::path::PathBuf> {
    let n_std = concorde_load::graph::STD_GRAPH.len();
    let is_ephemeral_crate = |cid: usize| {
        ld.crates.get(cid).is_some_and(|c| {
            c.name == "concorde_pm_host"
                || (c.root_file != u32::MAX
                    && ld.files.get(c.root_file as usize).is_some_and(|rf| is_ephemeral_pm_path(&rf.path)))
        })
    };
    let mut out: Vec<std::path::PathBuf> = ld
        .files
        .iter()
        .filter(|f| {
            let cid = f.crate_id as usize;
            cid >= n_std && !is_ephemeral_crate(cid) && !is_ephemeral_pm_path(&f.path)
        })
        .map(|f| f.path.clone())
        .collect();
    for d in &ld.data {
        if ld.files.get(d.includer as usize).is_some_and(|f| {
            let cid = f.crate_id as usize;
            cid >= n_std && !is_ephemeral_crate(cid) && !is_ephemeral_pm_path(&f.path)
        }) && !is_ephemeral_pm_path(&d.path)
        {
            out.push(d.path.clone());
        }
    }
    for (_, p) in &cfg.externs {
        if let Some(path) = p {
            out.push(std::path::PathBuf::from(path));
        }
    }
    if let Some(pack) = crate::inc::resolve_std_pack(cfg) {
        out.push(pack);
    }
    out
}

/// Returns `(abs_path, crate_name, mod_path)` for every `.rs` source file belonging to `own` crates (user crate +
/// non-registry local path library crates), skipping registry crates and ephemeral `concorde-pm-*` scratch files.
pub(crate) fn own_rs_files(ld: &concorde_load::Loaded, cr: &Crates<'_>) -> Vec<(std::path::PathBuf, String, String)> {
    let n_std = concorde_load::graph::STD_GRAPH.len();
    let last = ld.crates.len().saturating_sub(1);
    let mut own_meta: Vec<(String, std::path::PathBuf)> = Vec::with_capacity(cr.libs.len() + 1);
    let mut cid_to_idx: Vec<Option<usize>> = vec![None; ld.crates.len()];
    if last < cid_to_idx.len() {
        cid_to_idx[last] = Some(own_meta.len());
        own_meta.push((cr.name.clone(), cr.abs.clone()));
    }
    for &(i, m) in &cr.libs {
        let cid = n_std + i;
        if cid < cid_to_idx.len()
            && !crate::libs::in_registry(&m.root)
            && !is_ephemeral_pm_path(&m.root)
            && m.name != "concorde_pm_host"
        {
            cid_to_idx[cid] = Some(own_meta.len());
            own_meta.push((m.name.clone(), m.root.clone()));
        }
    }
    let mut out = Vec::new();
    for f in &ld.files {
        if !f.path.extension().is_some_and(|e| e == "rs") || is_ephemeral_pm_path(&f.path) {
            continue;
        }
        let cid = f.crate_id as usize;
        if let Some(idx) = cid_to_idx.get(cid).copied().flatten() {
            let (cname, root) = &own_meta[idx];
            let mp = mod_path_of_file(root, &f.path);
            out.push((f.path.clone(), cname.clone(), mp));
        }
    }
    out
}

/// Crates lowering counts as user crates (`concorde_lower::Env::libs`): user crate first, then loaded libraries.
/// When `disable_lib_ovf` is true (non-shared proc-macro host built without overflow checks), library crates inside
/// the host also lower without overflow checks so `Logos`/`syn`/`quote`/`bevy_reflect_derive` run at `-O2` speed.
pub(crate) fn lib_krates(
    cfg: &Cfg,
    cr: &Crates<'_>,
    user: u32,
    lib_ids: &[Option<u32>],
    disable_lib_ovf: bool,
) -> std::sync::Arc<[concorde_lower::inst::LibKrate]> {
    let user_entry = concorde_lower::inst::LibKrate {
        krate: user,
        file: cr.shown.clone(),
        root: cr.abs.clone(),
        overflow_checks: if cfg.pm_host && !crate::pm::pm_debug_enabled() { false } else { cfg.overflow_checks },
        disambiguator: crate::libs::disambiguator(&cr.name, &cfg.metadata),
        optimize: cfg.optimize,
    };
    let libs = cr.libs.iter().enumerate().zip(lib_ids).filter_map(|((pos, (_, m)), id)| {
        let fast_host = disable_lib_ovf || cr.host_only_libs.get(pos).copied().unwrap_or(false);
        Some(concorde_lower::inst::LibKrate {
            krate: (*id)?,
            file: m.given.clone(),
            root: m.root.clone(),
            overflow_checks: if fast_host { false } else { m.overflow_checks },
            disambiguator: crate::libs::disambiguator(&m.name, &m.metadata),
            optimize: fast_host || cfg.optimize,
        })
    });
    std::iter::once(user_entry).chain(libs).collect()
}

#[cfg(test)]
mod tests {
    use super::{LOWER_CAPS, lower_caps_for, should_fail_on_reach_stubs};

    #[test]
    fn reachable_stubs_fail_by_default_with_escape_hatch() {
        assert!(!should_fail_on_reach_stubs(0, false, false, false));
        assert!(should_fail_on_reach_stubs(1, false, false, false));
        assert!(!should_fail_on_reach_stubs(1, false, false, true));
        assert!(!should_fail_on_reach_stubs(1, true, false, false));
        assert!(!should_fail_on_reach_stubs(1, false, true, false));
    }

    #[test]
    fn lower_caps_for_scales_across_all_tiers() {
        let main_only = lower_caps_for(0, 54_516);
        assert_eq!((main_only.ops, main_only.funcs, main_only.blocks), (1 << 21, 1 << 16, 1 << 19));

        let main_only_med = lower_caps_for(0, 65_000);
        assert_eq!((main_only_med.ops, main_only_med.funcs, main_only_med.blocks), (1 << 22, 1 << 17, 1 << 20));

        let main_only_selfhost = lower_caps_for(0, 115_000);
        assert_eq!(
            (main_only_selfhost.ops, main_only_selfhost.funcs, main_only_selfhost.blocks),
            (1 << 24, 1 << 19, 1 << 22)
        );

        let main_only_bevy = lower_caps_for(0, 348_951);
        assert_eq!(
            (main_only_bevy.ops, main_only_bevy.funcs, main_only_bevy.blocks),
            (LOWER_CAPS.ops, LOWER_CAPS.funcs, LOWER_CAPS.blocks)
        );

        let small = lower_caps_for(32_000, 54_516);
        assert_eq!((small.ops, small.funcs, small.blocks), (1 << 23, 1 << 18, 1 << 21));

        let medium = lower_caps_for(70_000, 120_000);
        assert_eq!((medium.ops, medium.funcs, medium.blocks), (1 << 24, 1 << 19, 1 << 22));

        // High root count promotes tier even when n_defs fits a smaller bucket.
        let root_promoted = lower_caps_for(50_000, 60_000);
        assert_eq!((root_promoted.ops, root_promoted.funcs, root_promoted.blocks), (1 << 24, 1 << 19, 1 << 22));

        let large = lower_caps_for(180_000, 220_000);
        assert_eq!((large.ops, large.funcs, large.blocks), (LOWER_CAPS.ops, LOWER_CAPS.funcs, LOWER_CAPS.blocks));

        let bevy = lower_caps_for(260_000, 348_951);
        assert_eq!((bevy.ops, bevy.funcs, bevy.blocks), (1 << 26, 1 << 20, 1 << 23));

        // Build scripts (`n_roots == 0`, `n_defs <= 75k`) use the lean 17.25 MiB tier, scaling cleanly above 75k.
        let bs_lean = super::lower_caps_for_build(0, 65_000, true);
        assert_eq!((bs_lean.ops, bs_lean.funcs, bs_lean.blocks), (1 << 20, 1 << 16, 1 << 18));
        let bs_large = super::lower_caps_for_build(0, 80_000, true);
        assert_eq!((bs_large.ops, bs_large.funcs, bs_large.blocks), (1 << 22, 1 << 17, 1 << 20));
    }

    #[test]
    fn proc_macro_crate_type_sets_cfg_and_sysroot_flag() {
        let cfg = super::Cfg { crate_type: Some("proc-macro".into()), ..Default::default() };
        assert!(cfg.user_cfgs().iter().any(|c| c == "proc_macro"));
        let cr = super::Crates {
            abs: std::path::PathBuf::from("src/lib.rs"),
            shown: "src/lib.rs".into(),
            name: "my_macros".into(),
            strip: "/sysroot/lib/rustlib/src/rust/".into(),
            libs: vec![],
            host_only_libs: vec![],
        };
        let opts = super::front_options(&cfg, &cr, "use proc_macro::TokenStream;\n", &[], vec![]);
        assert!(opts.proc_macro, "Rust 2018+ proc-macro crates must enable proc_macro without `extern crate`");
        assert!(!opts.test);
        assert_eq!(opts.std_tier, concorde_front::StdTier::FullStd);
    }

    #[test]
    fn front_options_selects_tiered_std_graph_soundly_for_no_std_and_alloc_crates() {
        use concorde_front::StdTier;
        let cr = super::Crates {
            abs: std::path::PathBuf::from("src/lib.rs"),
            shown: "src/lib.rs".into(),
            name: "hashbrown_like".into(),
            strip: "/sysroot/lib/rustlib/src/rust/".into(),
            libs: vec![],
            host_only_libs: vec![],
        };
        // `concorde check` on `#![no_std]` crate: CoreOnly vs CoreAlloc vs FullStd (when `feature=std`).
        let mut check_cfg = super::Cfg { check_only: true, ..Default::default() };
        let opts_core = super::front_options(&check_cfg, &cr, "#![no_std]\npub fn f() -> u32 { 1 }\n", &[], vec![]);
        assert_eq!(opts_core.std_tier, StdTier::CoreOnly);
        let opts_alloc = super::front_options(
            &check_cfg,
            &cr,
            "#![no_std]\nextern crate alloc;\npub fn f() {}\n",
            &[],
            vec![],
        );
        assert_eq!(opts_alloc.std_tier, StdTier::CoreAlloc);
        let feat_src = "#![cfg_attr(not(feature = \"std\"), no_std)]\n#[cfg(feature = \"alloc\")]\nextern crate alloc;\n";
        assert_eq!(super::front_options(&check_cfg, &cr, feat_src, &[], vec![]).std_tier, StdTier::CoreOnly);
        check_cfg.cfgs.push("feature=alloc".into());
        assert_eq!(super::front_options(&check_cfg, &cr, feat_src, &[], vec![]).std_tier, StdTier::CoreAlloc);
        check_cfg.cfgs.push("feature=std".into());
        assert_eq!(super::front_options(&check_cfg, &cr, feat_src, &[], vec![]).std_tier, StdTier::FullStd);

        // Linked library with `FullStd` or legacy `None` upgrades tier conservatively; `CoreAlloc` lib upgrades `CoreOnly`.
        let check_plain = super::Cfg { check_only: true, ..Default::default() };
        let alloc_lib = crate::libs::Manifest {
            name: "alloc_dep".into(),
            root: std::path::PathBuf::from("dep/lib.rs"),
            sysroot_externs: Some((false, false)),
            std_tier: Some(StdTier::CoreAlloc),
            ..Default::default()
        };
        let legacy_lib = crate::libs::Manifest {
            name: "legacy_dep".into(),
            root: std::path::PathBuf::from("dep2/lib.rs"),
            sysroot_externs: Some((false, false)),
            std_tier: None,
            ..Default::default()
        };
        assert_eq!(
            super::front_options(&check_plain, &cr, "#![no_std]\n", &[(&alloc_lib, vec![])], vec![]).std_tier,
            StdTier::CoreAlloc
        );
        assert_eq!(
            super::front_options(&check_plain, &cr, "#![no_std]\n", &[(&legacy_lib, vec![])], vec![]).std_tier,
            StdTier::FullStd
        );

        // Host binary without `#[panic_handler]` stays `FullStd`; with `#[panic_handler]` uses `CoreOnly`.
        let bin_cfg = super::Cfg::default();
        assert_eq!(super::front_options(&bin_cfg, &cr, "#![no_std]\nfn main() {}\n", &[], vec![]).std_tier, StdTier::FullStd);
        assert_eq!(
            super::front_options(
                &bin_cfg,
                &cr,
                "#![no_std]\n#[panic_handler]\nfn p(_: &core::panic::PanicInfo) -> ! { loop {} }\n",
                &[],
                vec![],
            )
            .std_tier,
            StdTier::CoreOnly
        );

        // Real `hashbrown`-style `#![cfg_attr(not(test), no_std)]` & `#![cfg_attr(not(doc), no_std)]` with
        // `#[cfg(test)]` & doc-comment `extern crate test`: must NOT set `opts.test = true` and must select
        // `StdTier::CoreAlloc` when `test`/`doc` are off!
        let hb_src = r##"
//! Example doc-test:
//! ```
//! extern crate test;
//! ```
#![cfg_attr(not(doc), no_std)]
#[cfg(test)]
extern crate std;
#[cfg(test)]
extern crate test;
#[cfg(test)]
mod tests {
    extern crate test;
}
extern crate alloc;
pub fn probe() {}
"##;
        let hb_opts = super::front_options(&check_plain, &cr, hb_src, &[], vec![]);
        assert!(!hb_opts.test, "cfg(test) and doc-comment `extern crate test` must not enable opts.test");
        assert!(!hb_opts.proc_macro);
        assert_eq!(hb_opts.std_tier, StdTier::CoreAlloc);

        // `--test` always stays `FullStd`.
        let test_cfg = super::Cfg { check_only: true, test: Some(false), ..Default::default() };
        assert_eq!(super::front_options(&test_cfg, &cr, "#![no_std]\n", &[], vec![]).std_tier, StdTier::FullStd);

        // Manifest `std-tier` roundtrip.
        let txt = alloc_lib.to_text();
        assert!(txt.contains("std-tier\talloc\n"), "{txt}");
        assert_eq!(crate::libs::Manifest::parse(&txt).unwrap().std_tier, Some(StdTier::CoreAlloc));
    }
}
