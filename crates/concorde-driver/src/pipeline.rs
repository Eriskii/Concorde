//! The stages of one build, each over everything at once: the front half over the full std graph, the bodies of every
//! linked crate parsed, expanded, flattened and resolved in one batch, type-checked in one parallel batch, every
//! non-generic function lowered with the generic instances they need, then the CPU code generator.

use crate::back::back;
use crate::score::Score;
use concorde_codegen::ir::{Caps, ModuleBuf};
use concorde_cpu::trace;
use concorde_front::{Options, run_with};
use concorde_load::{LibCrate, UserCrate};
use std::time::Instant;

#[derive(Default)]
pub struct Cfg {
    pub file: String,
    pub out: String,
    pub timings: bool,
    pub dump_ir: bool,
    /// `-C panic=abort`: the user crate has `cfg(panic = "abort")` and a panic aborts (`panic_abort`).
    pub panic_abort: bool,
    /// `-C debug-assertions` (default: on at `opt-level=0`): the user crate's `debug_assertions` and `ub_checks` cfgs.
    pub debug_assertions: bool,
    /// `-C overflow-checks` (default: as debug assertions): the user crate's `overflow_checks` cfg, and whether the
    /// arithmetic of its functions and of std's `#[rustc_inherit_overflow_checks]` ones checks for overflow.
    pub overflow_checks: bool,
    /// `-Z ub-checks` (default: as debug assertions): the user crate's `ub_checks` cfg.
    pub ub_checks: bool,
    /// `-C opt-level` in `1..=254` (`-O`, `-O1..3,s,z,4+`): what LLVM's optimizations make observable (`LibKrate::optimize`).
    pub optimize: bool,
    /// Optimization mode passed to lowering (`concorde_lower::opt_mode::*`: `0` = Aggressive Default `-O0`, `1..=3` =
    /// `-O1..3`, `4..=250` = `-O4+` intense, `253`/`254` = `-Os`/`-Oz`, `255` = `--fast`).
    pub opt_mode: u8,
    /// `--no-borrowck`: explicitly skip NLL borrow checking (for raw unchecked prototyping; `--fast` alone keeps
    /// borrowck ON).
    pub no_borrowck: bool,
    /// Stub user-crate failures too and always print the scoreboard (`concorde scoreboard`).
    pub keep_going: bool,
    /// The user crate's edition and extra `--cfg`s.
    pub edition: u16,
    pub cfgs: Vec<String>,
    /// `--test`: the user crate is built as rustc builds a test (cfg `test`, libtest's harness as the entry, libtest
    /// compiled with the std graph); with `-Z panic-abort-tests` too (`Some(true)`), under `-C panic=abort` the
    /// harness runs each test in a child process.
    pub test: Option<bool>,
    /// Native library search directories (`-L`) and libraries (`-l`, besides the user crate's `#[link]`s). The
    /// directories are also where `extern crate name;` finds a library's manifest (`libs.rs`).
    pub lib_dirs: Vec<String>,
    pub libs: Vec<String>,
    /// macOS framework search directories (`-L framework=DIR`, `-F DIR`) and frameworks (`-l framework=NAME`,
    /// besides `#[link(name = "..", kind = "framework")]` attributes).
    pub framework_dirs: Vec<String>,
    pub frameworks: Vec<String>,
    /// `--extern name[=path]`: library crates compiled from source with this one (`libs.rs`).
    pub externs: Vec<(String, Option<String>)>,
    /// `--crate-name`, `--crate-type`, `--out-dir` (where a library's manifest goes) and `--env-set` (`env!`).
    pub crate_name: Option<String>,
    pub crate_type: Option<String>,
    pub out_dir: Option<String>,
    pub env_set: Vec<(String, String)>,
    /// `--remap-path-prefix FROM=TO` (the last matching one applies) and `--remap-path-scope` (`macro` or `all`, the
    /// default, makes `file!` and panic locations show the remapped path).
    pub remap: Vec<(String, String)>,
    pub remap_scope: Option<String>,
    /// `-C metadata`: the user crate's disambiguator in symbols (`libs::disambiguator`).
    pub metadata: Vec<String>,
    pub threads: usize,
    /// This is an unpinned Cargo `build_script_build` compilation: caps worker threads/shards and releases the
    /// cross-process GPU lock after `front` (using CPU check + CPU codegen) so 6 concurrent build scripts pipeline
    /// cleanly instead of piling up on the GPU lock and thrashing cores.
    pub build_script: bool,
    /// This is the build of a proc-macro host (`pm.rs`): its proc-macro crates get their macro lists, and their
    /// macros are not run.
    pub pm_host: bool,
    /// A host's build: where the macro list goes once its front has made it (`concorde_front::Options::pm_decls`).
    pub pm_decls: Option<std::sync::mpsc::Sender<Vec<(u32, concorde_expand::procmacro::PmDecl)>>>,
}

impl Cfg {
    /// `path` (as named on the command line) as `file!` and panic locations show it: rustc's `--remap-path-prefix`
    /// applied to the path as given, when the scope includes macros.
    pub fn shown_path(&self, path: &str) -> String {
        let in_scope =
            self.remap_scope.as_deref().is_none_or(|s| s.split(',').any(|x| matches!(x.trim(), "macro" | "all")));
        if in_scope && let Some((from, to)) = self.remap.iter().rev().find(|(f, _)| path.starts_with(f.as_str())) {
            return format!("{to}{}", &path[from.len()..]);
        }
        path.to_string()
    }

    /// The crate's `--cfg`s plus the cfgs its codegen options imply (`panic="abort"`, `debug_assertions`,
    /// `overflow_checks`, `ub_checks`).
    pub fn user_cfgs(&self) -> Vec<String> {
        self.cfgs
            .iter()
            .cloned()
            .chain(self.panic_abort.then(|| "panic=abort".to_string()))
            .chain(self.debug_assertions.then(|| "debug_assertions".to_string()))
            .chain(self.overflow_checks.then(|| "overflow_checks".to_string()))
            .chain(self.ub_checks.then(|| "ub_checks".to_string()))
            .collect()
    }
}

pub(crate) fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// Phase B of lowering runs in at most this many shards, one per thread. The output does not depend on it (nor on the
/// thread count): the merge places everything by key (docs/LOWER.md).
pub(crate) const LOWER_SHARDS: usize = 16;

/// The front's wait for its Metal context in the last build of this process (us): the GPU lock's wait, if another
/// process held it (the macro host's build reports it).
pub static FRONT_CTX_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The build of a proc-macro host (`pm.rs`): its stages, with what failed to compile reported.
pub fn build_host(cfg: &Cfg, t0: Instant) -> Result<Vec<std::path::PathBuf>, String> {
    let mut sc = Score { threads: cfg.threads, ..Default::default() };
    let r = stages(cfg, t0, &mut sc);
    crate::codegen::join_unlinks();
    host_report(cfg, &sc, r.as_ref().err());
    r
}

/// The end of a macro host's build: its scoreboard (`CONCORDE_PM_TIMINGS`), else a warning when some of the functions
/// it reaches failed to compile.
pub(crate) fn host_report(cfg: &Cfg, sc: &Score, err: Option<&String>) {
    if cfg.timings {
        sc.print(&cfg.file, err);
    } else if sc.reach_stubs > 0 {
        eprintln!(
            "concorde: warning: {} functions the proc-macro host reaches failed to compile and abort if called",
            sc.reach_stubs
        );
    }
}

/// Builds the program `cfg` names; returns the source files its own crate read (its dep-info).
pub fn build(cfg: &Cfg, t0: Instant) -> Result<Vec<std::path::PathBuf>, String> {
    let mut sc = Score { threads: cfg.threads, ..Default::default() };
    let r = stages(cfg, t0, &mut sc);
    crate::codegen::join_unlinks();
    sc.total_ms = ms(t0);
    let lock = concorde_gpu::lock_wait_ms();
    if lock > 0.0 {
        sc.notes.push(format!("GPU lock: waited {lock:.1} ms for another process's GPU work (in the total)"));
    }
    if cfg.timings || (cfg.keep_going && r.is_err()) {
        sc.print(&cfg.file, r.as_ref().err());
    } else if sc.reach_stubs > 0 {
        eprintln!(
            "concorde: warning: {} functions reachable from main failed to compile and abort if called (--timings lists why)",
            sc.reach_stubs
        );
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
    let library = format!("{}/lib/rustlib/src/rust/library", env!("CONCORDE_SYSROOT"));
    let mut opts = Options::new(&library);
    // Everything: `core_arch` and `core_simd` are compiled like the rest; every body is parsed, expanded and resolved
    // in the front (`Options::bodies`).
    opts.lazy = false;
    opts.bodies = true;

    // Every body's paths are made on this thread beside the tables (`tables.rs`), not in the front, which still
    // resolves what collect needs (its header pass).
    opts.defer_body_paths = true;
    opts.user = Some(UserCrate {
        name: cr.name.clone(),
        root: cr.abs.clone(),
        edition: cfg.edition,
        // rustc's `debug_assertions`, `overflow_checks` and `ub_checks`, one by one.
        debug: false,
        features: vec![],
        // `--test` sets cfg `test` for the user crate only (not for the libraries it links).
        cfgs: cfg.user_cfgs().into_iter().chain(cfg.test.is_some().then(|| "test".to_string())).collect(),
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
    // A program that links libtest (`extern crate test;`, for `test::black_box`, or built with `--test`, which runs
    // it through libtest's harness) compiles it too. The program's module files count (`extern crate test;` in a
    // `#[path]` module of `numbers-arithmetic/saturating-float-casts.rs` left `test` unresolved).
    let mut user_files: Option<Vec<(std::path::PathBuf, String)>> = None;
    let names = |src: &str, name: &str| crate::libs::extern_crates(src).iter().any(|n| n == name);
    let mut in_user = |name: &str| {
        names(user_src, name)
            || user_files.get_or_insert_with(|| crate::modwalk::crate_files(&cr.abs)).iter().any(|f| names(&f.1, name))
    };
    let mut lib_has_test = false;
    let mut lib_has_pm = false;
    let need_test = cfg.test.is_none() && !in_user("test");
    let need_pm = !in_user("proc_macro");
    if need_test || need_pm {
        for (m, _) in libs {
            let (t, pm) = match m.sysroot_externs {
                Some(flags) => flags,
                None => match std::fs::read_to_string(&m.root) {
                    Ok(s) => {
                        let ex = crate::libs::extern_crates(&s);
                        (ex.iter().any(|n| n == "test"), ex.iter().any(|n| n == "proc_macro"))
                    }
                    Err(_) => (false, false),
                },
            };
            lib_has_test |= t;
            lib_has_pm |= pm;
            if (!need_test || lib_has_test) && (!need_pm || lib_has_pm) {
                break;
            }
        }
    }
    opts.test = !need_test || lib_has_test;
    // `extern crate proc_macro;` (a program may link it; it panics outside of a proc macro) loads it too.
    opts.proc_macro = !need_pm || lib_has_pm;
    opts.harness = cfg.test.map(|abort_tests| abort_tests && cfg.panic_abort);
    opts
}

fn stages(cfg: &Cfg, t0: Instant, sc: &mut Score) -> Result<Vec<std::path::PathBuf>, String> {
    let strip = format!("{}/lib/rustlib/src/rust/", env!("CONCORDE_SYSROOT"));
    let abs = std::fs::canonicalize(&cfg.file).map_err(|e| format!("{}: {e}", cfg.file))?;
    // rustc's default crate name: the file stem with `-` as `_` (`type_name`, `module_path!` show it), unless
    // `--crate-name` or `#![crate_name]` says otherwise.
    let user_src = std::fs::read_to_string(&abs).unwrap_or_default();
    let name = crate::libs::crate_name(&abs, &user_src, cfg.crate_name.as_deref());
    // The library crates it names, each compiled from source here like the std graph (`libs.rs`).
    let mut graph = crate::libs::graph(&abs, cfg)?;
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
        if let Some(files) = crate::pm::share::build(cfg, t0, sc, cr, &user_src, &graph, &used)? {
            return Ok(files);
        }
    }
    let pm = if !used.is_empty() {
        let span = trace::span("proc-macro host: wait for its macro list");
        let p = crate::pm::prepare(cfg, &mut graph, &used, t0)?;
        drop(span);
        sc.stage("proc-macro host: its build's macro list (then this build starts beside it)", p.list_ms);
        Some(p)
    } else {
        None
    };
    let libs: Vec<(&crate::libs::Manifest, Vec<(String, usize)>)> =
        graph.libs.iter().zip(&graph.deps).map(|(m, d)| (m, d.clone())).collect();
    let cr = Crates { abs, shown, name, strip, libs: graph.libs.iter().enumerate().collect(), host_only_libs: vec![] };
    let mut opts = front_options(cfg, &cr, &user_src, &libs, graph.user.clone());
    opts.pm = pm.as_ref().map(|p| p.setup.clone());
    if cfg.pm_host {
        opts.proc_macro = true;
        // The crates it serves, in the order its root lists them (the stubs of a host of its own are not).
        opts.pm_host_crates = graph.user.iter().map(|d| d.1).filter(|&i| crate::pm::is_pm(&graph.libs[i])).collect();
        opts.pm_decls = cfg.pm_decls.clone();
    }
    let t = Instant::now();
    let span = trace::span("front");
    let sj = side_job(cfg.threads);
    let (front, side) = run_with(&opts, t0, |ex| sj(ex, None))?;
    drop(span);
    sc.stage("front (load..collect, full graph) [cpu+gpu]", ms(t));
    // The program's back end runs once the host is up (its build's error fails this one).
    if let Some(p) = &pm {
        let (host_ms, waited) = p.wait()?;
        sc.stage("proc-macro host: build (std graph, proc_macro, the macro crates) and start, beside", host_ms);
        sc.stage_sub("of which the front's invocations waited for it", p.front_wait_ms());
        sc.stage_sub("of which this build waited for it after its front", waited);
        sc.stage_sub("the GPU lock's wait (another process held it), in both", concorde_gpu::lock_wait_ms());
    }
    back(cfg, sc, &cr, front, side, None, None).map(|b| b.user_files)
}

/// What the front's side job makes (`side_job`): the bodies flattened ahead, and the item nodes by token.
pub(crate) type Side = (Option<concorde_check::prep::preflat::PreFlat>, concorde_cpu::FxMap<u32, u32>);

/// The front's side job: every body flattened while the front's last stages run (`concorde_check::prep::preflat`; with
/// `from`, those of the crates from that expander id on), and the item nodes by token on a thread of its own beside the
/// flattening (the side job must end before collect: the two one after the other ended 3-7 ms before it).
pub(crate) fn side_job(threads: usize) -> impl Fn(&concorde_expand::driver::Expander, Option<u16>) -> Side + Sync {
    move |ex, from| {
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

/// Right-sized merged `ModuleBuf` capacities for a build with `n_roots` non-generic roots and `n_defs` body defs:
/// avoids 572 MiB Metal buffer allocations on cold `std` / build scripts (~137 MiB = 6.5x headroom) while sizing
/// multi-hundred-crate graphs (e.g. 380-crate Bevy: 349k defs, 1.43M funcs) up front so `merge` never reallocates.
pub(crate) fn lower_caps_for(n_roots: usize, n_defs: usize) -> Caps {
    if n_defs <= 70_000 && n_roots <= 48_000 {
        Caps { ops: 1 << 23, funcs: 1 << 18, blocks: 1 << 21 }
    } else if n_defs <= 150_000 && n_roots <= 110_000 {
        Caps { ops: 1 << 24, funcs: 1 << 19, blocks: 1 << 22 }
    } else if n_defs <= 260_000 && n_roots <= 200_000 {
        LOWER_CAPS
    } else {
        Caps { ops: 1 << 27, funcs: 1 << 21, blocks: 1 << 24 }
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
    pub(crate) fn make_for(
        ctx: &concorde_gpu::MetalContext,
        threads: usize,
        n_roots: usize,
        n_defs: usize,
    ) -> Ahead {
        let span = trace::span("lowering's module (beside the check)");
        let module = ModuleBuf::new(ctx, lower_caps_for(n_roots, n_defs)).ok();
        drop(span);
        Ahead { module, lower: Some(concorde_lower::Ahead::make_for(ctx, LOWER_SHARDS.min(threads), n_roots)) }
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
        overflow_checks: cfg.overflow_checks,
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
    use super::{LOWER_CAPS, lower_caps_for};

    #[test]
    fn lower_caps_for_scales_across_all_tiers() {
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
        assert_eq!((bevy.ops, bevy.funcs, bevy.blocks), (1 << 27, 1 << 21, 1 << 24));
    }
}
