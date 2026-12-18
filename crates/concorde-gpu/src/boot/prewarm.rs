//! Library and pipeline builds that start the moment the device exists, on threads of their own.
//!
//! `boot::prewarm(specs)` records each library and, once the device thread has published the device, compiles it
//! on a thread of its own and creates all its pipelines on one thread per kernel (the same shape as
//! `MetalContext::prewarm`, minus the wait for the caller). `MetalContext::prewarm` and `pipeline` then adopt the
//! finished objects of any library whose label and source text match, blocking only if the build is still running,
//! so nothing compiles twice. A library whose build failed is ignored here; the normal path compiles it again and
//! reports the error.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{MTLComputePipelineState, MTLDevice, MTLLibrary};

use super::{BootGpu, threads};
use crate::build::{LibrarySpec, combine};
use crate::sendable::Shared;

type Library = Retained<ProtocolObject<dyn MTLLibrary>>;
type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

/// The finished objects of one library build.
pub(crate) struct Built {
    pub lib: Library,
    pub compile_ms: f64,
    /// `(kernel name, pipeline, creation ms)` for every kernel that was built.
    pub psos: Vec<(String, Pipeline, f64)>,
}

#[derive(Default)]
struct State {
    done: bool,
    error: Option<String>,
    lib: Option<Shared<Library>>,
    compile_ms: f64,
    psos: Vec<(String, Shared<Pipeline>, f64)>,
    /// Pipelines still being created.
    open: usize,
}

/// One library being built, shared between the builder threads and whoever waits for it.
pub(crate) struct LibBuild {
    label: String,
    source_hash: u64,
    source: String,
    kernels: Vec<String>,
    state: Mutex<State>,
    ready: Condvar,
}

fn fnv64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

impl LibBuild {
    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Records a failure and finishes the build (waiters wake up and see the error).
    fn fail(&self, error: String) {
        let mut st = self.lock();
        st.error.get_or_insert(error);
        finish(&mut st);
        self.ready.notify_all();
    }

    /// Blocks until the build finished and returns its objects.
    pub(crate) fn wait(&self) -> Result<Built, String> {
        let mut st = self.lock();
        while !st.done {
            st = self.ready.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        if let Some(e) = &st.error {
            return Err(e.clone());
        }
        let lib = st.lib.as_ref().ok_or("library missing")?.0.clone();
        let psos = st.psos.iter().map(|(n, p, ms)| (n.clone(), p.0.clone(), *ms)).collect();
        Ok(Built { lib, compile_ms: st.compile_ms, psos })
    }
}

/// Builds started and not finished. When the last of them finishes, the boot is done for the CPU's pools
/// (`concorde_cpu::note_boot_done`: the loader's workers and the pools made from then on leave the utility class).
static OPEN: AtomicUsize = AtomicUsize::new(0);

/// Marks a build done (once) and counts it finished.
fn finish(st: &mut State) {
    if !st.done {
        st.done = true;
        if OPEN.fetch_sub(1, Ordering::AcqRel) == 1 {
            concorde_cpu::note_boot_done();
        }
    }
}

/// Marks a build failed if its thread unwinds before finishing it, so waiters never hang.
struct FailOnUnwind(Arc<LibBuild>);

impl Drop for FailOnUnwind {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.fail("boot builder thread panicked".to_string());
        }
    }
}

#[derive(Default)]
struct Registry {
    all: Vec<Arc<LibBuild>>,
    /// Registered before the device existed.
    waiting: Vec<Arc<LibBuild>>,
}

static REGISTRY: Mutex<Registry> = Mutex::new(Registry { all: Vec::new(), waiting: Vec::new() });

fn registry() -> std::sync::MutexGuard<'static, Registry> {
    REGISTRY.lock().unwrap_or_else(|e| e.into_inner())
}

/// Starts building `specs` as soon as the device exists (immediately if it already does), starting boot itself if
/// that has not happened. Cheap: records the sources and returns; a library already registered with the same label
/// and source is skipped. Give it every library the run is likely to need, with all their kernels: a context that
/// declares the same libraries (`register_all`) adopts the results when it prewarms them.
pub fn prewarm(specs: &[LibrarySpec]) {
    if !concorde_cpu::Capabilities::global().has_gpu() {
        return;
    }
    super::start();
    register(specs);
}

/// Like `prewarm`, returning the build of each spec (existing or new) in order.
pub(crate) fn register(specs: &[LibrarySpec]) -> Vec<Arc<LibBuild>> {
    let defer_lock = crate::guard::defer_process_lock();
    let mut reg = registry();
    let mut out = Vec::with_capacity(specs.len());
    for spec in specs {
        // Under `CONCORDE_DEFER_GPU_LOCK=1` (concurrent Cargo `build_script_build`s), `Awake` is never started,
        // so skip compiling its shader library on boot threads.
        if defer_lock && spec.label == crate::awake::SPEC.label {
            continue;
        }
        let source = combine(spec, "");
        let source_hash = fnv64(source.as_bytes());
        if let Some(b) =
            reg.all.iter().find(|b| b.source_hash == source_hash && b.label == spec.label && b.source == source)
        {
            out.push(b.clone());
            continue;
        }
        let b = Arc::new(LibBuild {
            label: spec.label.to_string(),
            source_hash,
            source,
            kernels: spec.kernels.iter().map(|k| k.to_string()).collect(),
            state: Mutex::new(State::default()),
            ready: Condvar::new(),
        });
        reg.all.push(b.clone());
        match super::gpu() {
            Some(Ok(gpu)) => {
                OPEN.fetch_add(1, Ordering::AcqRel);
                start_build(gpu, b.clone())
            }
            Some(Err(e)) => {
                OPEN.fetch_add(1, Ordering::AcqRel);
                b.fail(e.clone())
            }
            None => reg.waiting.push(b.clone()),
        }
        out.push(b);
    }
    out
}

/// Called by the device thread right after it published the device: starts every build registered so far.
pub(super) fn device_ready(gpu: &'static BootGpu) {
    let waiting = std::mem::take(&mut registry().waiting);
    if waiting.is_empty() && OPEN.load(Ordering::Acquire) == 0 {
        concorde_cpu::note_boot_done();
    }
    // All counted before any starts, so the count reaches zero only once every one of them is done.
    OPEN.fetch_add(waiting.len(), Ordering::AcqRel);
    for b in waiting {
        start_build(gpu, b);
    }
}

/// Called by the device thread when there is no device: fails every build registered so far.
pub(super) fn device_failed(error: &str) {
    let waiting = std::mem::take(&mut registry().waiting);
    OPEN.fetch_add(waiting.len(), Ordering::AcqRel);
    for b in waiting {
        b.fail(error.to_string());
    }
    concorde_cpu::note_boot_done();
}

/// Non-blocking lookup of the boot build for this exact library `(label, source)`, if one was registered.
pub(crate) fn find_build(label: &str, source: &str) -> Option<Arc<LibBuild>> {
    let source_hash = fnv64(source.as_bytes());
    registry()
        .all
        .iter()
        .find(|b| b.source_hash == source_hash && b.label == label && b.source == source)
        .cloned()
}

/// The finished (or still running, then waited for) build of the library with this label and source, if one was
/// registered and succeeded.
#[cfg(test)]
pub(crate) fn adopt(label: &str, source: &str) -> Option<Built> {
    find_build(label, source)?.wait().ok()
}

/// Bounded boot prewarm work queue: replaces ~185 per-library/per-kernel OS thread spawns with at most `max_workers`
/// short-lived worker threads draining libraries first and pipelines second, eliminating `pthread_create` + `mmap`
/// thundering-herd contention against `front: load` while keeping Metal shader compilation fully parallel.
#[derive(Default)]
struct WorkQueue {
    libs: VecDeque<(&'static BootGpu, Arc<LibBuild>)>,
    psos: VecDeque<(&'static BootGpu, Arc<LibBuild>, Shared<Library>, usize)>,
    workers: usize,
}

static WORK: Mutex<WorkQueue> = Mutex::new(WorkQueue { libs: VecDeque::new(), psos: VecDeque::new(), workers: 0 });

fn max_prewarm_workers() -> usize {
    concorde_cpu::Capabilities::global().cpu_threads.clamp(2, 6)
}

fn spawn_workers_locked(q: &mut WorkQueue) {
    let pending = q.libs.len() + q.psos.len();
    let want = max_prewarm_workers().min(pending);
    while q.workers < want {
        q.workers += 1;
        threads::spawn(worker_loop);
    }
}

struct WorkerGuard;
impl Drop for WorkerGuard {
    fn drop(&mut self) {
        let mut q = WORK.lock().unwrap_or_else(|e| e.into_inner());
        q.workers = q.workers.saturating_sub(1);
    }
}

fn worker_loop() {
    let _guard = WorkerGuard;
    loop {
        enum Job {
            Lib(&'static BootGpu, Arc<LibBuild>),
            Pso(&'static BootGpu, Arc<LibBuild>, Shared<Library>, usize),
        }
        let job = {
            let mut q = WORK.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((gpu, b)) = q.libs.pop_front() {
                Job::Lib(gpu, b)
            } else if let Some((gpu, b, lib, idx)) = q.psos.pop_front() {
                Job::Pso(gpu, b, lib, idx)
            } else {
                return;
            }
        };
        match job {
            Job::Lib(gpu, b) => compile_lib(gpu, b),
            Job::Pso(gpu, b, lib, idx) => create_pipeline(gpu, &b, &lib.0, &b.kernels[idx]),
        }
    }
}

fn start_build(gpu: &'static BootGpu, b: Arc<LibBuild>) {
    let mut q = WORK.lock().unwrap_or_else(|e| e.into_inner());
    q.libs.push_back((gpu, b));
    spawn_workers_locked(&mut q);
}

fn compile_lib(gpu: &'static BootGpu, b: Arc<LibBuild>) {
    let _guard = FailOnUnwind(b.clone());
    let t = Instant::now();
    let span = concorde_cpu::trace::span_with(|| format!("boot: compile {}", b.label));
    let lib = match gpu.device().newLibraryWithSource_options_error(&NSString::from_str(&b.source), None) {
        Ok(lib) => lib,
        Err(e) => {
            return b.fail(format!("Metal shader compilation failed ({}):\n{}", b.label, e.localizedDescription()));
        }
    };
    drop(span);
    {
        let mut st = b.lock();
        st.lib = Some(Shared(lib.clone()));
        st.compile_ms = t.elapsed().as_secs_f64() * 1000.0;
        st.open = b.kernels.len();
        if st.open == 0 {
            finish(&mut st);
            b.ready.notify_all();
        }
    }
    let lib = Shared(lib);
    if b.kernels.len() > 1 {
        let mut q = WORK.lock().unwrap_or_else(|e| e.into_inner());
        for idx in 1..b.kernels.len() {
            q.psos.push_back((gpu, b.clone(), Shared(lib.0.clone()), idx));
        }
        spawn_workers_locked(&mut q);
    }
    if let Some(k) = b.kernels.first() {
        create_pipeline(gpu, &b, &lib.0, k);
    }
}

fn create_pipeline(gpu: &BootGpu, b: &Arc<LibBuild>, lib: &Library, kernel: &str) {
    let _guard = FailOnUnwind(b.clone());
    let t = Instant::now();
    let _span = concorde_cpu::trace::span_with(|| format!("boot: pipeline {kernel}"));
    let made = lib
        .newFunctionWithName(&NSString::from_str(kernel))
        .ok_or_else(|| format!("kernel '{kernel}' not found in library '{}'", b.label))
        .and_then(|f| {
            gpu.device()
                .newComputePipelineStateWithFunction_error(&f)
                .map_err(|e| format!("pipeline '{kernel}' of library '{}': {}", b.label, e.localizedDescription()))
        });
    let ms = t.elapsed().as_secs_f64() * 1000.0;
    let mut st = b.lock();
    match made {
        Ok(pso) => {
            crate::flight::name_pipeline(&pso, kernel);
            st.psos.push((kernel.to_string(), Shared(pso), ms))
        }
        Err(e) => {
            st.error.get_or_insert(e);
        }
    }
    st.open -= 1;
    if st.open == 0 {
        finish(&mut st);
        b.ready.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MetalContext;

    const SRC: &str = "#include <metal_stdlib>\nusing namespace metal;\n\
        kernel void boot_unit_fill(device uint* out [[buffer(0)]], uint gid [[thread_position_in_grid]]) { out[gid] = gid + 3u; }\n";
    const SPEC: LibrarySpec<'static> =
        LibrarySpec { label: "boot_unit", sources: &[("t.metal", SRC)], kernels: &["boot_unit_fill"] };

    #[test]
    fn a_context_adopts_the_boot_built_library_and_pipeline() {
        prewarm(&[SPEC]);
        prewarm(&[SPEC]); // same label and source: skipped
        assert_eq!(registry().all.iter().filter(|b| b.label == "boot_unit").count(), 1);

        let mut ctx = MetalContext::empty().unwrap();
        assert!(ctx.startup().boot, "boot is running, so the context must take its device");
        ctx.declare_libraries(&[SPEC]).unwrap();
        let built = adopt(SPEC.label, &combine(&SPEC, "")).expect("boot build succeeded");
        assert_eq!(built.psos.len(), 1);

        ctx.prewarm(&["boot_unit_fill"]).unwrap();
        let ours = ctx.pipeline("boot_unit_fill") as *const ProtocolObject<dyn MTLComputePipelineState>;
        let theirs = Retained::as_ptr(&built.psos[0].1);
        assert_eq!(ours, theirs, "the context must reuse the pipeline boot created, not build its own");
        let report = ctx.libraries();
        assert_eq!(report.len(), 1);
        assert!((report[0].compile_ms - built.compile_ms).abs() < 1e-9);

        let buf = ctx.alloc_buffer::<u32>(1000).unwrap();
        let batch = ctx.begin_batch().unwrap();
        batch.bind_pipeline(ctx.pipeline("boot_unit_fill"));
        batch.set_buffer(0, &buf);
        batch.dispatch_threads(1000, 256);
        batch.commit_and_wait().unwrap();
        assert!(buf.as_slice().iter().enumerate().all(|(i, &v)| v == i as u32 + 3));
    }

    #[test]
    fn a_different_source_is_not_adopted_and_a_bad_library_reports_its_error() {
        const BAD: LibrarySpec<'static> = LibrarySpec {
            label: "boot_unit_bad",
            sources: &[("bad.metal", "this is not metal")],
            kernels: &["boot_unit_nothing"],
        };
        prewarm(&[BAD]);
        assert!(adopt(BAD.label, &combine(&BAD, "")).is_none(), "a failed build is never adopted");
        let mut ctx = MetalContext::empty().unwrap();
        ctx.declare_libraries(&[BAD]).unwrap();
        let err = ctx.prewarm(&["boot_unit_nothing"]).unwrap_err();
        assert!(err.contains("boot_unit_bad"), "{err}");
        // Same label, other text: the registry does not match it.
        assert!(adopt("boot_unit", "// other source").is_none());
    }
}
