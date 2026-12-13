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

/// Whether code generation runs on the GPU (`CONCORDE_CG=gpu`; the CPU twin otherwise).
pub fn on_gpu() -> bool {
    std::env::var("CONCORDE_CG").is_ok_and(|v| v == "gpu")
}

/// Whether the CPU back end leaves out of the executable the functions nothing in it refers to, as `ld -dead_strip`
/// (every function is still generated and checked; `CONCORDE_STRIP=0` writes them all).
pub fn strip() -> bool {
    std::env::var_os("CONCORDE_STRIP").is_none_or(|v| v != "0")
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

/// Waits for the previous outputs' unlinking (long done by the end of code generation): the process ends with every
/// other thread stopped (`concorde_cpu::exit`), which would leave a file behind.
pub fn join_unlinks() {
    for h in std::mem::take(&mut *UNLINKS.lock().unwrap_or_else(|e| e.into_inner())) {
        let _ = h.join();
    }
}

/// Compiles `m` to `out`, stubbing rejected functions (user functions only when `keep_going`). Pushes the wall ms of
/// each back-end run to `runs`.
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
) -> Result<Vec<Rejected>, String> {
    // A new file every time (the kernel caches code-signature state per vnode): an old one is renamed out of the way
    // and unlinked on a thread of its own (removing std hello's 24 MB took about 2 ms), joined before the end
    // (`join_unlinks`).
    let old = format!("{out}.old-{}", std::process::id());
    if std::fs::rename(out, &old).is_ok() {
        let h = std::thread::spawn(move || std::fs::remove_file(old));
        UNLINKS.lock().unwrap_or_else(|e| e.into_inner()).push(h);
    }
    // On the GPU first (`on_gpu`): one command buffer, its worst case checked against the limit before it is
    // submitted. Anything it cannot do (a module over the limit, an op it rejects) goes to the CPU twin below, which
    // also finds every rejected op at once.
    if on_gpu() {
        let t = std::time::Instant::now();
        let span = concorde_cpu::trace::span("codegen: back end run (GPU)");
        let r = concorde_codegen::compile::Backend::new(gpu, None).and_then(|(be, _)| be.compile(gpu, m, out, true));
        drop(span);
        runs.push(t.elapsed().as_secs_f64() * 1e3);
        match r {
            Ok(tm) => {
                if std::env::var_os("CONCORDE_CG_TIME").is_some() {
                    eprintln!(
                        "[cg gpu] worst {:.1} image {:.2} file {:.2} buffers {:.2} encode {:.2} gpu wall {:.2} busy {:.2} touch {:.2} finish {:.2} total {:.2} ms",
                        tm.worst_ms,
                        tm.image_ms,
                        tm.file_ms,
                        tm.buffers_ms,
                        tm.encode_ms,
                        tm.gpu_wall_ms,
                        tm.gpu_busy_ms,
                        tm.touch_ms,
                        tm.finish_ms,
                        tm.total_ms
                    );
                }
                return Ok(vec![]);
            }
            Err(e) if std::env::var_os("CONCORDE_CG_TIME").is_some() => eprintln!("[cg gpu] {e}; the CPU twin instead"),
            Err(_) => {}
        }
    }
    let mut rejected = vec![];
    let be = CpuBackend::new().dead_strip(strip());
    codegen_repeat(&be, m, out);
    // Each run reports every op it could not emit; all their functions are stubbed before the next run. Stubs always
    // compile, so a second run normally succeeds (a third covers a function pushed out of range by the first stubs).
    for _ in 0..MAX_RUNS {
        let _ = std::fs::remove_file(out);
        let t = std::time::Instant::now();
        let span = concorde_cpu::trace::span("codegen: back end run");
        let r = be.compile_collect(m, out);
        drop(span);
        if std::env::var_os("CONCORDE_CG_TIME").is_some()
            && let Ok(tm) = &r
        {
            eprintln!(
                "[cg] strip {:.2} image {:.2} measure+scan {:.2} layout+copy {:.2} emit(+reloc+unwind) {:.2} sha {:.2} write {:.2} total {:.2} ms; file {} B text {} B, {} ops, {} of {} functions kept",
                tm.strip_ms,
                tm.image_ms,
                tm.measure_scan_ms,
                tm.layout_image_ms,
                tm.emit_ms,
                tm.sha_ms,
                tm.write_ms,
                tm.total_ms,
                tm.file_bytes,
                tm.text_bytes,
                m.n_ops,
                tm.kept_funcs,
                tm.funcs
            );
        }
        runs.push(t.elapsed().as_secs_f64() * 1e3);
        // Ops it could not emit in functions the executable leaves out do not need another run: their functions are
        // stubbed below like the others, which changes nothing in the executable already written.
        let (bad, written) = match r {
            Ok(tm) if tm.dead_rejects.is_empty() => return Ok(rejected),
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
            // (A function of the user crate the executable leaves out cannot be reached: it is stubbed and counted like
            // the others; so is one `main` does not reach: rustc's linker strips it, and the reference with it,
            // `linking/executable-no-mangle-strip`. One the executable keeps and `main` reaches fails the build: a
            // const's initializer with a frame too big for the back end, `[42u8; 32 << 20]`, is evaluated at compile
            // time and left out.)
            if ls.user.get(f) == Some(&true) && ls.reachable.get(f) != Some(&false) && !keep_going && !written {
                let _ = std::fs::remove_file(out);
                return Err(format!("codegen error at op {n} ({:?}): {why} (in {name})", m.ops()[n as usize]));
            }
            let op = m.ops()[n as usize];
            stub_in_place(m, f, end, &mut undo);
            let at = format!("op code {} type {} variant {}", op.code, op.ty, op.flags & 7);
            if std::env::var_os("CONCORDE_REJECT_OPS").is_some() {
                eprintln!("rejected {name}{}: {op:?}", if written { " (not in the executable)" } else { "" });
            }
            rejected.push(Rejected { func: f, reason: format!("codegen: {why} ({at})") });
        }
        if written {
            return Ok(rejected);
        }
    }
    Err(format!("code generation still fails after {MAX_RUNS} runs ({} functions stubbed)", rejected.len()))
}

/// Development aid (`CONCORDE_CODEGEN_REPEAT=N`): before the real back end run, runs it N times on the same module into
/// a file beside the output and prints each run's wall time and a hash of the file, so that a change to the back end's
/// machinery can be timed alone (and shown to write the same file), without the rest of the build's noise.
fn codegen_repeat(be: &CpuBackend, m: &concorde_codegen::ir::ModuleBuf, out: &str) {
    let Some(n) = std::env::var("CONCORDE_CODEGEN_REPEAT").ok().and_then(|v| v.parse::<usize>().ok()) else { return };
    let path = format!("{out}.repeat");
    let (mut walls, mut hashes) = (vec![], vec![]);
    for i in 0..n {
        let t = std::time::Instant::now();
        let r = be.compile_collect(m, &path);
        let wall = t.elapsed().as_secs_f64() * 1e3;
        let hash = std::fs::read(&path).map_or(0, |b| {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            b.hash(&mut h);
            h.finish()
        });
        eprintln!(
            "[codegen repeat] run {i}: {wall:.2} ms{}, file {hash:016x}",
            if r.is_ok() { "" } else { " (failed)" }
        );
        walls.push(wall);
        if !hashes.contains(&hash) {
            hashes.push(hash);
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    let _ = std::fs::remove_file(&path);
    walls.sort_by(f64::total_cmp);
    if let (Some(min), Some(med)) = (walls.first(), walls.get(walls.len() / 2)) {
        eprintln!("[codegen repeat] min {min:.2} median {med:.2} ms, {} distinct files", hashes.len());
    }
}
