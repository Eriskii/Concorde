//! Lazy, parallel library registry.
//!
//! Registering a library (`declare`) only records its source and kernel names; nothing compiles. Compiling is the
//! largest fixed cost of a cold run, so it happens only for the kernels a run actually uses:
//!
//! - `prewarm(names)` compiles the needed libraries in parallel, then creates the needed pipelines in parallel
//!   (one thread per job). Wall time is about the slowest library plus the slowest pipeline, not their sum.
//! - `pipeline(name)` builds on first use if nobody prewarmed it (serially; slower).
//!
//! Metal's `MTLDevice` and `MTLLibrary` are documented thread-safe, which is what makes the worker threads sound.
//! Libraries that `boot::prewarm` already started on the boot threads are adopted instead of compiled again.

use std::cell::{Cell, OnceCell};
use std::collections::HashMap;
use std::time::Instant;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{MTLComputePipelineState, MTLDevice, MTLLibrary};

use crate::boot;
use crate::registry::{LibraryReport, PipelineReport};
use crate::sendable::Shared;

pub(crate) type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
type Library = Retained<ProtocolObject<dyn MTLLibrary>>;
type Device = ProtocolObject<dyn MTLDevice>;

/// Source text and kernel list of one library. `sources` are concatenated in order.
#[derive(Clone, Copy)]
pub struct LibrarySpec<'a> {
    pub label: &'a str,
    pub sources: &'a [(&'a str, &'a str)],
    pub kernels: &'a [&'a str],
}

struct LibSlot {
    label: String,
    source: String,
    kernels: Vec<String>,
    lib: OnceCell<Library>,
    compile_ms: Cell<f64>,
}

struct KernelSlot {
    lib: usize,
    pso: OnceCell<Pipeline>,
    create_ms: Cell<f64>,
}

#[derive(Default)]
pub(crate) struct Libraries {
    libs: Vec<LibSlot>,
    kernels: HashMap<String, KernelSlot>,
    salt: Option<String>,
    build_ms: Cell<f64>,
}

/// The source text of `spec` as compiled: every kernel renamed with `suffix` (the salt) unless it is empty.
pub(crate) fn combine(spec: &LibrarySpec, suffix: &str) -> String {
    let mut combined = String::new();
    for k in spec.kernels.iter().filter(|_| !suffix.is_empty()) {
        combined.push_str(&format!("#define {k} {k}{suffix}\n"));
    }
    for (name, src) in spec.sources {
        combined.push_str(&format!("\n// ===== {name} =====\n"));
        combined.push_str(src);
        combined.push('\n');
    }
    combined
}

impl Libraries {
    /// Applies to libraries declared afterwards. See `MetalContext::set_source_salt`.
    pub(crate) fn set_salt(&mut self, salt: Option<String>) {
        self.salt = salt;
    }

    pub(crate) fn has_library(&self, label: &str) -> bool {
        self.libs.iter().any(|l| l.label == label)
    }

    pub(crate) fn build_ms(&self) -> f64 {
        self.build_ms.get()
    }

    /// Records libraries without compiling. Labels already declared are skipped; a kernel name that is already
    /// taken (or repeated) is an error and nothing is recorded.
    pub(crate) fn declare(&mut self, specs: &[LibrarySpec]) -> Result<(), String> {
        let todo: Vec<&LibrarySpec> = specs.iter().filter(|s| !self.has_library(s.label)).collect();
        let mut seen = std::collections::HashSet::new();
        for spec in &todo {
            for k in spec.kernels {
                if self.kernels.contains_key(*k) || !seen.insert(*k) {
                    return Err(format!("kernel name '{k}' of library '{}' is already registered", spec.label));
                }
            }
        }
        let suffix = self.salt.as_ref().map(|s| format!("__{s}")).unwrap_or_default();
        for spec in todo {
            let lib = self.libs.len();
            self.libs.push(LibSlot {
                label: spec.label.to_string(),
                source: combine(spec, &suffix),
                kernels: spec.kernels.iter().map(|k| k.to_string()).collect(),
                lib: OnceCell::new(),
                compile_ms: Cell::new(0.0),
            });
            for k in spec.kernels {
                self.kernels.insert(k.to_string(), KernelSlot { lib, pso: OnceCell::new(), create_ms: Cell::new(0.0) });
            }
        }
        Ok(())
    }

    /// Builds the named kernels (compiling their libraries first). Already built ones cost nothing.
    pub(crate) fn prewarm(&self, device: &Device, names: &[&str]) -> Result<(), String> {
        let mut slots = Vec::new();
        for name in names {
            let slot = self.kernels.get(*name).ok_or_else(|| format!("unknown kernel '{name}'"))?;
            if slot.pso.get().is_none() && !slots.iter().any(|(n, _): &(&str, &KernelSlot)| n == name) {
                slots.push((*name, slot));
            }
        }
        if slots.is_empty() {
            return Ok(());
        }
        let t = Instant::now();
        let _span =
            concorde_cpu::trace::span_with(|| format!("gpu: build or adopt {} kernels ({})", slots.len(), slots[0].0));
        let mut errors = Vec::new();

        // Phase 1: look up per-library boot builds without blocking, wait ONLY on the specific libraries needed for
        // `names` (never blocking on unrelated background libraries like `concorde-codegen`), and overlap waiting on
        // boot builds with compiling any non-boot libraries in parallel.
        let mut need: Vec<usize> =
            slots.iter().map(|(_, s)| s.lib).filter(|&l| self.libs[l].lib.get().is_none()).collect();
        need.sort_unstable();
        need.dedup();
        let mut boot_jobs: Vec<(usize, std::sync::Arc<boot::LibBuild>)> = Vec::new();
        let mut fresh: Vec<usize> = Vec::new();
        for l in need {
            let slot = &self.libs[l];
            if let Some(b) = boot::find_build(&slot.label, &slot.source) {
                boot_jobs.push((l, b));
            } else {
                fresh.push(l);
            }
        }
        let (boot_results, fresh_results) = if !boot_jobs.is_empty() && !fresh.is_empty() {
            let fresh_sources: Vec<(&str, &str)> =
                fresh.iter().map(|&l| (&*self.libs[l].label, &*self.libs[l].source)).collect();
            std::thread::scope(|s| {
                let h = s.spawn(move || {
                    Shared(boot_jobs.into_iter().map(|(l, b)| (l, b.wait())).collect::<Vec<_>>())
                });
                let fr = compile_parallel(device, &fresh_sources);
                (h.join().expect("boot wait thread panicked").0, fr)
            })
        } else {
            let br: Vec<(usize, Result<boot::Built, String>)> =
                boot_jobs.into_iter().map(|(l, b)| (l, b.wait())).collect();
            let fr = if fresh.is_empty() {
                Vec::new()
            } else {
                let fresh_sources: Vec<(&str, &str)> =
                    fresh.iter().map(|&l| (&*self.libs[l].label, &*self.libs[l].source)).collect();
                compile_parallel(device, &fresh_sources)
            };
            (br, fr)
        };
        let mut retry: Vec<usize> = Vec::new();
        for (l, res) in boot_results {
            if let Ok(built) = res {
                self.install_boot(l, built);
            } else {
                retry.push(l);
            }
        }
        for (&l, result) in fresh.iter().zip(fresh_results) {
            match result {
                Ok((lib, ms)) => {
                    let _ = self.libs[l].lib.set(lib);
                    self.libs[l].compile_ms.set(ms);
                }
                Err(e) => errors.push(e),
            }
        }
        if !retry.is_empty() {
            let retry_sources: Vec<(&str, &str)> =
                retry.iter().map(|&l| (&*self.libs[l].label, &*self.libs[l].source)).collect();
            for (&l, result) in retry.iter().zip(compile_parallel(device, &retry_sources)) {
                match result {
                    Ok((lib, ms)) => {
                        let _ = self.libs[l].lib.set(lib);
                        self.libs[l].compile_ms.set(ms);
                    }
                    Err(e) => errors.push(e),
                }
            }
        }

        // Phase 2: create the pipelines whose library compiled.
        let ready: Vec<&(&str, &KernelSlot)> =
            slots.iter().filter(|(_, s)| self.libs[s.lib].lib.get().is_some() && s.pso.get().is_none()).collect();
        let jobs: Vec<(&Library, String, &str)> = ready
            .iter()
            .map(|(name, s)| {
                let lib = &self.libs[s.lib];
                let suffix = self.salt.as_ref().map(|salt| format!("__{salt}")).unwrap_or_default();
                (lib.lib.get().unwrap(), format!("{name}{suffix}"), &*lib.label)
            })
            .collect();
        for ((name, slot), result) in ready.iter().map(|p| (p.0, p.1)).zip(create_parallel(device, &jobs)) {
            match result {
                Ok((pso, ms)) => {
                    let _ = slot.pso.set(pso);
                    slot.create_ms.set(ms);
                }
                Err(e) => errors.push(format!("  {name}: {e}")),
            }
        }
        self.build_ms.set(self.build_ms.get() + t.elapsed().as_secs_f64() * 1000.0);
        if errors.is_empty() { Ok(()) } else { Err(format!("Metal build failed:\n{}", errors.join("\n"))) }
    }

    /// Installs a finished boot build's library and pipelines into slot `l`.
    fn install_boot(&self, l: usize, built: boot::Built) {
        let slot = &self.libs[l];
        let _ = slot.lib.set(built.lib);
        slot.compile_ms.set(built.compile_ms);
        for (name, pso, ms) in built.psos {
            if let Some(k) = self.kernels.get(&name).filter(|k| k.lib == l) {
                let _ = k.pso.set(pso);
                k.create_ms.set(ms);
            }
        }
    }

    pub(crate) fn prewarm_all(&self, device: &Device) -> Result<(), String> {
        let names: Vec<&str> = self.kernels.keys().map(String::as_str).collect();
        self.prewarm(device, &names)
    }

    /// The pipeline of `name`, building it now if needed. Panics if the kernel is unknown or fails to build.
    pub(crate) fn pipeline(&self, device: &Device, name: &str) -> &Pipeline {
        let slot = self.kernels.get(name).unwrap_or_else(|| {
            panic!("Missing Metal pipeline '{name}': was the library registered (concorde_gpu::register_all)?")
        });
        if slot.pso.get().is_none()
            && let Err(e) = self.prewarm(device, &[name])
        {
            panic!("{e}");
        }
        slot.pso.get().expect("pipeline built")
    }

    /// Timings of every compiled library with its created pipelines, in declaration order.
    pub(crate) fn reports(&self) -> Vec<LibraryReport> {
        let mut out = Vec::new();
        for (i, lib) in self.libs.iter().enumerate() {
            if lib.lib.get().is_none() {
                continue;
            }
            let pipelines = lib
                .kernels
                .iter()
                .filter_map(|k| {
                    let slot = &self.kernels[k];
                    slot.pso.get()?;
                    debug_assert_eq!(slot.lib, i);
                    Some(PipelineReport { name: k.clone(), create_ms: slot.create_ms.get() })
                })
                .collect();
            out.push(LibraryReport {
                label: lib.label.clone(),
                source_bytes: lib.source.len(),
                compile_ms: lib.compile_ms.get(),
                pipelines,
            });
        }
        out
    }
}

/// Compiles `(label, source)` jobs across at most 8 threads.
fn compile_parallel(device: &Device, jobs: &[(&str, &str)]) -> Vec<Result<(Library, f64), String>> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    if jobs.len() <= 1 {
        return jobs
            .iter()
            .map(|&(label, src)| {
                let t = Instant::now();
                let lib = device
                    .newLibraryWithSource_options_error(&NSString::from_str(src), None)
                    .map_err(|e| format!("Metal shader compilation failed ({label}):\n{}", e.localizedDescription()))?;
                Ok((lib, t.elapsed().as_secs_f64() * 1000.0))
            })
            .collect();
    }
    let device = Shared(device);
    let next = AtomicUsize::new(0);
    let slots: Vec<std::sync::Mutex<Option<Result<(Shared<Library>, f64), String>>>> =
        (0..jobs.len()).map(|_| std::sync::Mutex::new(None)).collect();
    let workers = jobs.len().min(8);
    std::thread::scope(|scope| {
        for _ in 0..workers {
            let (device, next, slots) = (&device, &next, &slots);
            scope.spawn(move || loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= jobs.len() {
                    break;
                }
                let (label, src) = jobs[i];
                let t = Instant::now();
                let res = device
                    .0
                    .newLibraryWithSource_options_error(&NSString::from_str(src), None)
                    .map(|lib| (Shared(lib), t.elapsed().as_secs_f64() * 1000.0))
                    .map_err(|e| format!("Metal shader compilation failed ({label}):\n{}", e.localizedDescription()));
                *slots[i].lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
            });
        }
    });
    slots
        .into_iter()
        .map(|s| s.into_inner().unwrap_or_else(|e| e.into_inner()).expect("compile slot filled").map(|(l, ms)| (l.0, ms)))
        .collect()
}

/// Creates pipelines for `(library, function name, library label)` jobs across at most 8 threads.
fn create_parallel(device: &Device, jobs: &[(&Library, String, &str)]) -> Vec<Result<(Pipeline, f64), String>> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    if jobs.len() <= 1 {
        return jobs
            .iter()
            .map(|(lib, function, label)| {
                let t = Instant::now();
                let func = lib
                    .newFunctionWithName(&NSString::from_str(function))
                    .ok_or_else(|| format!("not found in library '{label}'"))?;
                let pso = device
                    .newComputePipelineStateWithFunction_error(&func)
                    .map_err(|e| e.localizedDescription().to_string())?;
                crate::flight::name_pipeline(&pso, function);
                Ok((pso, t.elapsed().as_secs_f64() * 1000.0))
            })
            .collect();
    }
    let device = Shared(device);
    let jobs_shared: Vec<(Shared<&Library>, &str, &str)> =
        jobs.iter().map(|(lib, func, label)| (Shared(*lib), func.as_str(), *label)).collect();
    let next = AtomicUsize::new(0);
    let slots: Vec<std::sync::Mutex<Option<Result<(Shared<Pipeline>, f64), String>>>> =
        (0..jobs.len()).map(|_| std::sync::Mutex::new(None)).collect();
    let workers = jobs.len().min(8);
    std::thread::scope(|scope| {
        for _ in 0..workers {
            let (device, jobs_shared, next, slots) = (&device, &jobs_shared, &next, &slots);
            scope.spawn(move || loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= jobs_shared.len() {
                    break;
                }
                let (lib, function, label) = (&jobs_shared[i].0, jobs_shared[i].1, jobs_shared[i].2);
                let t = Instant::now();
                let res = (|| {
                    let func = lib
                        .0
                        .newFunctionWithName(&NSString::from_str(function))
                        .ok_or_else(|| format!("not found in library '{label}'"))?;
                    let pso = device
                        .0
                        .newComputePipelineStateWithFunction_error(&func)
                        .map_err(|e| e.localizedDescription().to_string())?;
                    crate::flight::name_pipeline(&pso, function);
                    Ok((Shared(pso), t.elapsed().as_secs_f64() * 1000.0))
                })();
                *slots[i].lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
            });
        }
    });
    slots
        .into_iter()
        .map(|s| s.into_inner().unwrap_or_else(|e| e.into_inner()).expect("pipeline slot filled").map(|(p, ms)| (p.0, ms)))
        .collect()
}
