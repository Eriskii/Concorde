//! The end of a build after lowering: the front's world freed on threads of their own, code generation, link and
//! signature, the scoreboard's account of lowering's stubs and the back end's rejections.

use crate::back::BackOut;
use crate::pipeline::{Cfg, Crates, ms};
use crate::pm::share::HostTyped;
use crate::score::Score;
use concorde_codegen::ir::ModuleBuf;
use concorde_cpu::trace;
use std::time::Instant;

/// The front's world, handed to the thread that frees it.
pub(crate) struct SendWorld(pub concorde_front::WorldRest);
// SAFETY: only the freeing thread touches the world after the hand-over: the build thread keeps no reference to it or
// to its Metal context (the dump that borrowed it is forgotten first, the module's buffers hold Metal's own atomic
// reference counts, not the context's `Rc`s, and no batch of the context is in flight), and Metal objects may be
// released on any thread.
unsafe impl Send for SendWorld {}

impl SendWorld {
    /// Frees the world but its Metal context (its parts at once, `WorldRest::free`).
    fn free(self) {
        self.0.free();
    }
}

/// Whether the front's world and the GPU scratch are freed on threads of their own before the exit
/// (`CONCORDE_FREE_WORLD` is not `0`).
pub(crate) fn free_world() -> bool {
    std::env::var_os("CONCORDE_FREE_WORLD").is_none_or(|v| v != "0")
}

/// Code generation of the lowered module `m` (with lowering's `ls`), after the front's `world` is handed to threads
/// that free it (or, `keep`: the macro host of a shared world, its expander and loader's output go back to the front).
#[allow(clippy::too_many_arguments)]
pub(crate) fn generate(
    cfg: &Cfg,
    sc: &mut Score,
    cr: &Crates<'_>,
    world: concorde_front::World,
    m: ModuleBuf,
    mut ls: concorde_lower::Stats,
    tables: (concorde_check::facts::Facts, concorde_ty::solve_cpu::World),
    root_const: Vec<bool>,
    missing: Option<(std::thread::JoinHandle<Vec<bool>>, Vec<u32>, usize)>,
    keep: bool,
    mut typed_out: Option<HostTyped>,
    user_files: Vec<std::path::PathBuf>,
) -> Result<BackOut, String> {
    let (facts, sworld) = tables;
    // The macro host of a shared world: its lowering, which the program's starts from (with its module, as lowering
    // left it: what code generation changes in it is undone after, `codegen::Undo`).
    let prior = ls.prior.take().filter(|_| keep);
    let mut undo = prior.as_ref().map(|_| crate::codegen::Undo::default());
    // The Metal context stays here (code generation may run on the GPU); it is forgotten at the end.
    let (mut gpu, rest) = world.into_parts();
    // The macro host of a shared world gives the expander and the loader's output back to the front (the rest of its
    // world is freed on a thread of its own).
    let mut kept = None;
    let world = if keep {
        kept = Some(rest.into_front());
        None
    } else if free_world() {
        Some(SendWorld(rest))
    } else {
        std::mem::forget(rest);
        None
    };
    // The large blocks' reservations are trimmed to what they hold on a thread of its own while codegen runs: the
    // kernel's teardown at exit walks the whole range of every mapping with touched pages (docs/SPEED.md, "Exit").
    // `CONCORDE_TRIM=0` leaves them.
    let trim = !keep && std::env::var_os("CONCORDE_TRIM").is_none_or(|v| v != "0");
    if trim {
        std::thread::spawn(|| {
            // At the pool workers' class (`Utility`): codegen is short (about 6 ms for std hello since dead-stripping),
            // and what this and the world's freeing have not done by the exit is left to the kernel's teardown (at
            // `Background` they ended after codegen and the teardown grew by 7 ms; docs/SPEED.md, "Dead-stripping").
            concorde_cpu::Qos::Utility.set_current();
            let _s = trace::span("trim the large blocks' reservations");
            concorde_cpu::big::trim()
        });
    }
    if let Some(w) = world {
        std::thread::spawn(move || {
            concorde_cpu::Qos::Utility.set_current();
            let s = trace::span("free the front's world");
            w.free();
            drop(s);
            // The large blocks the world held went to the allocator's cache: unmapped too.
            if trim {
                let _s = trace::span("trim the blocks the world held");
                concorde_cpu::big::trim();
            }
        });
    }
    let mut m = m;
    codegen(cfg, sc, cr, &mut m, &ls, &facts.paths, root_const, missing, &mut gpu, undo.as_mut())?;
    // The process ends here: freeing the tables and the module would cost several ms (std hello world).
    std::mem::forget((facts, sworld));
    match (prior, typed_out.as_mut(), undo) {
        (Some(p), Some(t), Some(u)) => {
            u.apply(&mut m);
            t.lowered = Some((p, m));
        }
        _ => std::mem::forget(m),
    }
    let keep = match kept {
        Some((ex, ld)) => Some((gpu, ld, ex)),
        None => {
            std::mem::forget(gpu);
            None
        }
    };
    Ok(BackOut { user_files, keep, typed: typed_out })
}

/// Code generation, link and signature of the lowered module `m` (with lowering's `ls`) into `cfg.out`, with the
/// scoreboard's account of lowering's stubs and of what the back end rejected (`undo`: what it changed in `m` is
/// recorded, for a later lowering that starts from `m`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn codegen(
    cfg: &Cfg,
    sc: &mut Score,
    cr: &Crates<'_>,
    m: &mut ModuleBuf,
    ls: &concorde_lower::Stats,
    paths: &concorde_ty::dump::DefPaths,
    root_const: Vec<bool>,
    missing: Option<(std::thread::JoinHandle<Vec<bool>>, Vec<u32>, usize)>,
    gpu: &mut concorde_gpu::MetalContext,
    mut undo: Option<&mut crate::codegen::Undo>,
) -> Result<(), String> {
    let t = Instant::now();
    let span = trace::span("codegen");
    // The scoreboard's account of lowering's stubs (about 2 ms for std hello's 3.7k: their reasons normalized, the roots
    // by function) is made on a thread of its own while codegen runs.
    let (cg, lowered) = std::thread::scope(|scope| {
        let h = scope.spawn(|| {
            let _s = trace::span("scoreboard: lowering's stubs");
            Score::of_lowering(ls, root_const)
        });
        let cg = || {
            // The `-l`s and `-L`s of the library crates' manifests too.
            let names: Vec<String> =
                cfg.libs.iter().chain(cr.libs.iter().flat_map(|m| &m.1.link)).chain(&ls.link_libs).cloned().collect();
            let dirs: Vec<String> =
                cfg.lib_dirs.iter().chain(cr.libs.iter().flat_map(|m| &m.1.search)).cloned().collect();
            let libs = crate::native::NativeLibs::find(&names, &dirs)?;
            let mut rejected =
                crate::codegen::check_imports(m, ls, paths, cfg.keep_going, missing, &libs, undo.as_deref_mut())?;
            let t_imports = ms(t);
            let mut runs = vec![];
            rejected.extend(crate::codegen::compile(m, &cfg.out, ls, paths, cfg.keep_going, &mut runs, gpu, undo)?);
            Ok::<_, String>((rejected, t_imports, runs))
        };
        (cg(), h.join().expect("scoreboard thread"))
    });
    sc.take_lowering(lowered);
    let (rejected, t_imports, runs) = cg?;
    sc.take_rejected(&rejected, ls, paths);
    sc.stage("codegen + link + sign (cpu)", ms(t));
    drop(span);
    sc.stage_sub("imports libSystem lacks (stubs)", t_imports);
    for (i, r) in runs.iter().enumerate() {
        sc.stage_sub(&format!("back end run {} (then stubs what it rejected)", i + 1), *r);
    }
    sc.out_bytes = std::fs::metadata(&cfg.out).map_or(0, |m| m.len());
    Ok(())
}
