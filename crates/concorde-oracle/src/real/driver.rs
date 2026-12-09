//! The `rustc_driver` callbacks: run the requested dumps right after expansion, then stop.

use std::process::ExitCode;
use std::time::Instant;

use rustc_driver::{Callbacks, Compilation};
use rustc_interface::interface;
use rustc_middle::ty::TyCtxt;
use rustc_session::EarlyDiagCtxt;
use rustc_session::config::ErrorOutputType;

use super::ctx::Cx;
use super::out::{Sink, write_dump};
use crate::cli::{self, Dump, Opts};

/// Everything extracted from the expanded AST.
struct AstFacts {
    resolve: super::resolve::ResolveFacts,
    expansions: Sink,
}

struct Oracle {
    opts: Opts,
    /// Whether the crate had errors (the dumps may be partial).
    errors: bool,
    /// An I/O error while writing dumps.
    io_error: Option<String>,
    /// `-Ztrace-macros` notes, when the expansions dump is on.
    traced: Option<super::trace::Shared>,
}

impl Callbacks for Oracle {
    fn config(&mut self, config: &mut interface::Config) {
        if self.opts.dumps.contains(&Dump::Expansions) {
            self.traced = Some(super::trace::install(config));
        }
    }

    fn after_expansion<'tcx>(&mut self, _compiler: &interface::Compiler, tcx: TyCtxt<'tcx>) -> Compilation {
        let cx = Cx::new(tcx, &self.opts);
        // Facts that need the expanded AST are taken first: HIR lowering consumes the AST and the resolver tables.
        let t_ast = Instant::now();
        let ast_facts = {
            let (resolver, krate) = tcx.resolver_for_lowering();
            let (resolver, krate) = (&*resolver.borrow(), &*krate.borrow());
            let traced = self.traced.as_ref().map(|t| t.lock().unwrap().clone()).unwrap_or_default();
            AstFacts {
                resolve: super::resolve::collect(&cx, resolver, krate),
                expansions: if self.opts.dumps.contains(&Dump::Expansions) {
                    super::expansions::dump(&cx, resolver, krate, &traced)
                } else {
                    Sink::default()
                },
            }
        };
        let mut ast_facts = ast_facts;
        let ast_secs = t_ast.elapsed().as_secs_f64();
        eprintln!("concorde-oracle: ast facts (expansions + resolve) {ast_secs:.2}s");
        let mut results: Vec<(Dump, Sink, f64)> = Vec::new();
        for &d in &self.opts.dumps {
            let t = Instant::now();
            let sink: Sink = match d {
                Dump::Items => super::items::dump(&cx),
                Dump::Expansions => std::mem::take(&mut ast_facts.expansions),
                Dump::Resolve => super::resolve::dump(&cx, &ast_facts.resolve),
                Dump::Sigs => super::sigs::dump(&cx),
                Dump::Typeck => super::typeck::dump(&cx),
                Dump::Mono => super::mono::dump(&cx),
                Dump::Instances => super::instances::dump(&cx),
                Dump::Layout => super::layout::dump(&cx),
            };
            results.push((d, sink, t.elapsed().as_secs_f64()));
        }
        if self.opts.check {
            tcx.ensure_ok().analysis(());
        }
        self.errors = tcx.dcx().has_errors().is_some();
        for (d, sink, secs) in results {
            let lines = sink.finish();
            eprintln!("concorde-oracle: {:<10} {:>9} records {:>7.2}s", d.name(), lines.len(), secs);
            if let Err(e) = write_dump(self.opts.out_dir.as_deref(), d.name(), &lines) {
                self.io_error = Some(format!("{}: {e}", d.name()));
            }
        }
        Compilation::Stop
    }
}

/// rustc finds the *dependencies* of an `--extern` crate (std's `hashbrown` needs `rustc_std_workspace_alloc`) by
/// name and hash in the `-L` search paths, never through `--extern`, and falls back to the toolchain's own copy
/// (a different hash: E0460 "found possibly newer version"). Cargo therefore passes `-L dependency=DIR`; do the same
/// for every directory an `--extern` file lives in, so a `-Zbuild-std` deps directory works as it is.
fn add_extern_search_paths(args: &mut Vec<String>) {
    let mut dirs: Vec<String> = vec![];
    let mut i = 0;
    while i < args.len() {
        let value = match args[i].strip_prefix("--extern=") {
            Some(v) => Some(v.to_string()),
            None if args[i] == "--extern" => args.get(i + 1).cloned(),
            None => None,
        };
        i += 1;
        // `[options:]name=path`
        let Some(path) = value.as_deref().and_then(|v| v.split_once('=')).map(|(_, p)| p) else { continue };
        let Some(dir) = std::path::Path::new(path).parent().filter(|d| !d.as_os_str().is_empty()) else { continue };
        let dir = dir.to_string_lossy().to_string();
        if !dirs.contains(&dir) {
            dirs.push(dir);
        }
    }
    for d in dirs {
        args.push("-L".to_string());
        args.push(format!("dependency={d}"));
    }
}

pub fn main() -> ExitCode {
    let opts = match cli::parse(std::env::args()) {
        Ok(o) => o,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::from(2);
        }
    };
    // Std crates need unstable features; build-std runs rustc with RUSTC_BOOTSTRAP=1 too.
    if std::env::var_os("RUSTC_BOOTSTRAP").is_none() {
        // SAFETY: no other threads exist yet.
        unsafe { std::env::set_var("RUSTC_BOOTSTRAP", "1") };
    }
    if std::env::var_os("RUSTC_ICE").is_none() {
        // No `rustc-ice-*.txt` files in the working directory.
        // SAFETY: no other threads exist yet.
        unsafe { std::env::set_var("RUSTC_ICE", "0") };
    }
    let mut args = opts.rustc_args.clone();
    if !args.iter().any(|a| a == "--sysroot" || a.starts_with("--sysroot=")) && !super::ctx::sysroot().is_empty() {
        args.push(format!("--sysroot={}", super::ctx::sysroot()));
    }
    add_extern_search_paths(&mut args);
    let early_dcx = EarlyDiagCtxt::new(ErrorOutputType::default());
    rustc_driver::init_rustc_env_logger(&early_dcx);
    rustc_driver::install_ice_hook("https://github.com/rust-lang/rust/issues/new", |_| ());
    let mut cb = Oracle { opts, errors: false, io_error: None, traced: None };
    let code = rustc_driver::catch_with_exit_code(|| rustc_driver::run_compiler(&args, &mut cb));
    if let Some(e) = cb.io_error {
        eprintln!("concorde-oracle: write failed: {e}");
        return ExitCode::from(3);
    }
    if cb.errors {
        eprintln!("concorde-oracle: the crate has errors; dumps may be partial");
        return ExitCode::from(1);
    }
    code
}
