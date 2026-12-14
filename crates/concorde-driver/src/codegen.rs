//! Code generation with the same failure policy as lowering: a function the back end rejects (an op without a stencil
//! that slipped through, a value that does not fit its instruction field) is turned into a trap stub in place and the
//! module is generated again. A function that calls a libSystem symbol that does not exist (dyld would refuse to load
//! the executable) is stubbed the same way, and the import is bound to `abort` instead. Every such stub is reported.

use concorde_codegen::cpu::{CompileError, CpuBackend};
use concorde_codegen::ir::{ModuleBuf, Op};
use concorde_codegen::opcodes::{OP_CALLEXT, OP_GLOBALADDR, OP_PROLOGUE, OP_TRAP, TY_I8};
use concorde_lower::Stats;
use concorde_ty::dump::DefPaths;
use std::ffi::CString;

fn cg_gpu_enabled(has_gpu: bool, build_script: bool, env: Option<&str>) -> bool {
    if !has_gpu {
        return false;
    }
    match env {
        Some("cpu") => false,
        Some("gpu") => true,
        _ => !build_script,
    }
}

/// Whether code generation runs on the GPU: on by default whenever a Metal GPU is active (`Capabilities::has_gpu`),
/// unless `CONCORDE_CG=cpu` selects the CPU twin.
pub fn on_gpu() -> bool {
    on_gpu_for(false)
}

/// Whether code generation runs on the GPU for a build (`build_script` defaults to CPU codegen unless `CONCORDE_CG=gpu`
/// is set explicitly, so concurrent Cargo build scripts skip compiling the 3 Metal codegen libraries and stay off the
/// GPU lock during lowering and codegen).
pub fn on_gpu_for(build_script: bool) -> bool {
    let env = std::env::var("CONCORDE_CG").ok();
    cg_gpu_enabled(concorde_cpu::Capabilities::global().has_gpu(), build_script, env.as_deref())
}

/// Threads that look the imports up in libSystem.
const IMPORT_THREADS: usize = 8;

/// Code generation runs before giving up (every run stubs all the functions the previous one rejected).
const MAX_RUNS: usize = 4;

pub struct Rejected {
    pub func: usize,
    pub reason: String,
}

/// The function that contains op `n` (its ops run from a `Prologue`, the nearest at or before `n`, to the next one), and
/// the end of that run. Among functions that start at the same op, the highest id.
fn func_of(m: &ModuleBuf, n: u32) -> (usize, usize) {
    let ops = m.ops();
    let n = (n as usize).min(ops.len().saturating_sub(1));
    let first = (0..=n).rev().find(|&i| ops[i].code == OP_PROLOGUE).unwrap_or(0);
    let end = (n + 1..ops.len()).find(|&i| ops[i].code == OP_PROLOGUE).unwrap_or(ops.len());
    let fo = &m.func_first_op.as_slice()[..m.n_funcs];
    let f = m.measured.as_deref().and_then(|ms| ms.id_at(first as u32)).map(|f| f as usize).or_else(|| {
        // Not listed by the merge: the base's functions and those made after it (a scan of the starts).
        fo.iter().enumerate().filter(|&(_, &o)| o as usize == first).map(|(f, _)| f).max()
    });
    (f.unwrap_or(0), end)
}

/// What code generation changed in a module that a later build of the same world takes as its lowering's base (the
/// macro host's, `pm/share.rs`): the ops of the functions it stubbed and the imports before some were bound to `abort`.
/// The later build decides those again for itself (its own native libraries, its own stubs and counts).
#[derive(Default)]
pub struct Undo {
    ops: Vec<(usize, Vec<Op>)>,
    imports: Option<Vec<String>>,
}

impl Undo {
    /// Gives `m` back as lowering left it (but what its merge measured of the stubbed functions: measured again).
    pub fn apply(self, m: &mut ModuleBuf) {
        for (first, ops) in self.ops.into_iter().rev() {
            m.ops.as_mut_slice()[first + 1..first + 1 + ops.len()].copy_from_slice(&ops);
        }
        if let Some(i) = self.imports {
            m.imports = i;
        }
        m.dylibs.clear();
        m.import_lib.clear();
        m.strip_plan = None;
    }
}

fn stub_in_place(m: &mut ModuleBuf, f: usize, end: usize, undo: &mut Option<&mut Undo>) {
    // Keep the prologue; every other op becomes a trap (each one a block of its own, so block ids stay valid).
    let first = m.func_first_op.as_slice()[f] as usize;
    if let Some(u) = undo.as_deref_mut() {
        u.ops.push((first, m.ops()[first + 1..end].to_vec()));
    }
    let trap = Op { code: OP_TRAP, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 };
    for op in &mut m.ops.as_mut_slice()[first + 1..end] {
        *op = trap;
    }
    // What lowering's merge measured of it no longer holds (what lowering worked out the executable keeps does: a stub
    // refers to less).
    if let Some(ms) = m.measured.as_deref_mut() {
        ms.forget(first as u32);
    }
    if let Some(p) = m.strip_plan.as_deref_mut() {
        p.forget(first as u32);
    }
}

/// Imports libSystem (with what it re-exports) does not define, of `names` (lowering asks this beside its merge:
/// `Opts::import_check`).
pub fn missing_of(names: &[String]) -> Vec<bool> {
    let lib = CString::new("/usr/lib/libSystem.B.dylib").unwrap();
    // SAFETY: libSystem is loaded in every process; RTLD_NOLOAD only returns a handle to it.
    let h = unsafe { libc::dlopen(lib.as_ptr(), libc::RTLD_NOLOAD | libc::RTLD_LAZY) } as usize;
    let missing = |name: &String| {
        let Ok(c) = CString::new(name.strip_prefix('_').unwrap_or(name)) else { return true };
        // SAFETY: a symbol lookup in a loaded image.
        h != 0 && unsafe { libc::dlsym(h as *mut libc::c_void, c.as_ptr()) }.is_null()
    };
    // A lookup that misses searches every library libSystem re-exports (~8 us); thousands of them run on threads.
    let chunk = names.len().div_ceil(IMPORT_THREADS).max(64);
    std::thread::scope(|s| {
        let hs: Vec<_> =
            names.chunks(chunk).map(|c| s.spawn(move || c.iter().map(missing).collect::<Vec<bool>>())).collect();
        hs.into_iter().flat_map(|h| h.join().expect("import lookups")).collect()
    })
}

/// Binds the imports libSystem lacks to the native library `libs` that exports them (`ModuleBuf::import_lib`), stubs
/// every function that calls one none of them has, and binds those to `abort`.
pub fn check_imports(
    m: &mut ModuleBuf,
    ls: &Stats,
    paths: &DefPaths,
    keep_going: bool,
    asked: Option<(std::thread::JoinHandle<Vec<bool>>, Vec<u32>, usize)>,
    libs: &crate::native::NativeLibs,
    mut undo: Option<&mut Undo>,
) -> Result<Vec<Rejected>, String> {
    let _span = concorde_cpu::trace::span("codegen: imports libSystem lacks");
    // The answer lowering asked for beside its merge (with where the module's `CallExt` ops are), if the imports have
    // not changed since; else everything is looked up and scanned here.
    let (miss, calls) = match asked.and_then(|(h, calls, upto)| Some((h.join().ok()?, calls, upto))) {
        Some((v, calls, upto)) if v.len() == m.imports.len() && upto <= m.n_ops => (v, Some((calls, upto))),
        _ => (missing_of(&m.imports), None),
    };
    let mut miss = miss;
    if !libs.is_empty() {
        m.dylibs = libs.paths.clone();
        for (i, x) in miss.iter_mut().enumerate() {
            if *x && let Some(o) = libs.ordinal_of(&m.imports[i]) {
                m.import_lib.insert(m.imports[i].clone(), o);
                *x = false;
            }
        }
    }
    if !miss.iter().any(|&x| x) {
        return Ok(vec![]);
    }
    if let Some(u) = undo.as_deref_mut() {
        u.imports.get_or_insert_with(|| m.imports.clone());
    }
    let ops = m.ops();
    // (A `GlobalAddr` of an import, `sub` 2: an extern static.)
    let bad = |op: &Op| {
        (op.code == OP_CALLEXT || (op.code == OP_GLOBALADDR && op.flags & 7 == 2))
            && miss.get(op.a as usize) == Some(&true)
    };
    let hits: Vec<u32> = match calls {
        // The merge's calls, then the ops added after it (the entry wrapper).
        Some((calls, upto)) => calls
            .into_iter()
            .filter(|&n| bad(&ops[n as usize]))
            .chain((upto..ops.len()).filter(|&n| bad(&ops[n])).map(|n| n as u32))
            .collect(),
        None => ops.iter().enumerate().filter(|(_, op)| bad(op)).map(|(n, _)| n as u32).collect(),
    };
    let mut out = vec![];
    if !hits.is_empty() {
        let mut done = std::collections::HashSet::new();
        for &n in &hits {
            let (f, end) = func_of(m, n);
            if !done.insert(f) {
                continue;
            }
            let name = m.imports[m.ops()[n as usize].a as usize].clone();
            // (A function of the user crate that `main` does not reach is stubbed: rustc's linker strips it, and the
            // reference with it, `linking/executable-no-mangle-strip`.)
            if ls.user.get(f) == Some(&true) && ls.reachable.get(f) != Some(&false) && !keep_going {
                let also = if libs.is_empty() { String::new() } else { format!(" (nor {})", libs.paths.join(", ")) };
                return Err(format!("{} calls `{name}`, which libSystem does not define{also}", ls.name(f, paths)));
            }
            stub_in_place(m, f, end, &mut undo);
            out.push(Rejected { func: f, reason: format!("calls `{name}`, which libSystem does not define") });
        }
    }
    for (i, &x) in miss.iter().enumerate() {
        if x {
            m.imports[i] = "_abort".into();
        }
    }
    Ok(out)
}

/// The threads unlinking previous outputs (`compile`).
static UNLINKS: std::sync::Mutex<Vec<std::thread::JoinHandle<std::io::Result<()>>>> = std::sync::Mutex::new(Vec::new());

/// Waits for the previous outputs' unlinking before returning so no temporary `.old-*` file is left behind.
pub fn join_unlinks() {
    for h in std::mem::take(&mut *UNLINKS.lock().unwrap_or_else(|e| e.into_inner())) {
        let _ = h.join();
    }
}

/// Compiles `m` to `out`, stubbing rejected functions (user functions only when `keep_going`). Pushes the wall ms of
/// each back-end run to `runs`, and returns `(rejected, used_gpu)`.
#[allow(clippy::too_many_arguments)]
pub fn compile(
    m: &mut ModuleBuf,
    out: &str,
    ls: &Stats,
    paths: &DefPaths,
    keep_going: bool,
    runs: &mut Vec<f64>,
    gpu: &mut concorde_gpu::MetalContext,
    mut undo: Option<&mut Undo>,
    use_gpu: bool,
) -> Result<(Vec<Rejected>, bool), String> {
    // A new file every time (the kernel caches code-signature state per vnode): an old one is renamed out of the way
    // and unlinked on a thread of its own, joined before the end (`join_unlinks`).
    let old = format!("{out}.old-{}", std::process::id());
    if std::fs::rename(out, &old).is_ok() {
        let h = std::thread::spawn(move || std::fs::remove_file(old));
        UNLINKS.lock().unwrap_or_else(|e| e.into_inner()).push(h);
    }
    // On the GPU first (`use_gpu`): dead-stripped single command buffer, worst case checked under the budget before
    // commit. If a live op needs stubbing or the module exceeds the budget, falls through seamlessly to the CPU twin.
    if use_gpu {
        let t = std::time::Instant::now();
        let span = concorde_cpu::trace::span("codegen: back end run (GPU)");
        let r = concorde_codegen::compile::Backend::new(gpu, None)
            .and_then(|(be, _)| be.compile_stripped(gpu, m, out, true));
        drop(span);
        runs.push(t.elapsed().as_secs_f64() * 1e3);
        if r.is_ok() {
            return Ok((vec![], true));
        }
    }
    let mut rejected = vec![];
    // The functions nothing in the executable refers to are left out of it, as `ld -dead_strip` (every function is
    // still generated and checked).
    let be = CpuBackend::new().dead_strip(true);
    // Each run reports every op it could not emit; all their functions are stubbed before the next run. Stubs always
    // compile, so a second run normally succeeds (a third covers a function pushed out of range by the first stubs).
    for _ in 0..MAX_RUNS {
        let _ = std::fs::remove_file(out);
        let t = std::time::Instant::now();
        let span = concorde_cpu::trace::span("codegen: back end run");
        let r = be.compile_collect(m, out);
        drop(span);
        runs.push(t.elapsed().as_secs_f64() * 1e3);
        // Ops it could not emit in functions the executable leaves out do not need another run: their functions are
        // stubbed below like the others, which changes nothing in the executable already written.
        let (bad, written) = match r {
            Ok(tm) if tm.dead_rejects.is_empty() => return Ok((rejected, false)),
            Ok(tm) => (tm.dead_rejects, true),
            Err(CompileError::Other(e)) => return Err(e),
            Err(CompileError::Ops(v)) => (v, false),
        };
        let mut done = std::collections::HashSet::new();
        for &(n, why) in &bad {
            if n as usize >= m.n_ops {
                return Err(format!("codegen error at op {n}: {why}"));
            }
            let (f, end) = func_of(m, n);
            if !done.insert(f) {
                continue;
            }
            let name = ls.name(f, paths);
            if ls.user.get(f) == Some(&true) && ls.reachable.get(f) != Some(&false) && !keep_going && !written {
                let _ = std::fs::remove_file(out);
                return Err(format!("codegen error at op {n} ({:?}): {why} (in {name})", m.ops()[n as usize]));
            }
            let op = m.ops()[n as usize];
            stub_in_place(m, f, end, &mut undo);
            let at = format!("op code {} type {} variant {}", op.code, op.ty, op.flags & 7);
            rejected.push(Rejected { func: f, reason: format!("codegen: {why} ({at})") });
        }
        if written {
            return Ok((rejected, false));
        }
    }
    Err(format!("code generation still fails after {MAX_RUNS} runs ({} functions stubbed)", rejected.len()))
}

#[cfg(test)]
mod tests {
    use super::cg_gpu_enabled;

    #[test]
    fn build_script_defaults_to_cpu_codegen_and_honors_env() {
        assert!(cg_gpu_enabled(true, false, None));
        assert!(!cg_gpu_enabled(true, true, None));
        assert!(cg_gpu_enabled(true, true, Some("gpu")));
        assert!(!cg_gpu_enabled(true, false, Some("cpu")));
        assert!(!cg_gpu_enabled(false, false, Some("gpu")));
    }
}
