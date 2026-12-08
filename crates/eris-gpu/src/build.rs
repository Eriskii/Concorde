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

use std::cell::{Cell, OnceCell};
use std::collections::HashMap;
use std::time::Instant;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{MTLComputePipelineState, MTLDevice, MTLLibrary};

use crate::registry::{LibraryReport, PipelineReport};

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

/// A Metal object moved to or shared with a worker thread; see the module docs for why that is sound.
struct Shared<T>(T);
unsafe impl<T> Send for Shared<T> {}
unsafe impl<T> Sync for Shared<T> {}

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

fn combine(spec: &LibrarySpec, suffix: &str) -> String {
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

    pub(crate) fn has_kernel(&self, name: &str) -> bool {
        self.kernels.contains_key(name)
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
        let mut errors = Vec::new();

        // Phase 1: compile the libraries that are not compiled yet.
        let mut need: Vec<usize> =
            slots.iter().map(|(_, s)| s.lib).filter(|&l| self.libs[l].lib.get().is_none()).collect();
        need.sort_unstable();
        need.dedup();
        let sources: Vec<(&str, &str)> = need.iter().map(|&l| (&*self.libs[l].label, &*self.libs[l].source)).collect();
        for (&l, result) in need.iter().zip(compile_parallel(device, &sources)) {
            match result {
                Ok((lib, ms)) => {
                    let _ = self.libs[l].lib.set(lib);
                    self.libs[l].compile_ms.set(ms);
                }
                Err(e) => errors.push(e),
            }
        }

        // Phase 2: create the pipelines whose library compiled.
        let ready: Vec<&(&str, &KernelSlot)> =
            slots.iter().filter(|(_, s)| self.libs[s.lib].lib.get().is_some()).collect();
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

    pub(crate) fn prewarm_all(&self, device: &Device) -> Result<(), String> {
        let names: Vec<&str> = self.kernels.keys().map(String::as_str).collect();
        self.prewarm(device, &names)
    }

    /// The pipeline of `name`, building it now if needed. Panics if the kernel is unknown or fails to build.
    pub(crate) fn pipeline(&self, device: &Device, name: &str) -> &Pipeline {
        let slot = self.kernels.get(name).unwrap_or_else(|| {
            panic!("Missing Metal pipeline '{name}': was the library registered (eris_gpu::register_all)?")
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

/// Compiles `(label, source)` jobs, one thread each.
fn compile_parallel(device: &Device, jobs: &[(&str, &str)]) -> Vec<Result<(Library, f64), String>> {
    let device = Shared(device);
    let results: Vec<Result<(Shared<Library>, f64), String>> = std::thread::scope(|scope| {
        let handles: Vec<_> =
            jobs.iter()
                .map(|&(label, src)| {
                    let device = &device;
                    scope.spawn(move || {
                        let t = Instant::now();
                        let lib = device.0.newLibraryWithSource_options_error(&NSString::from_str(src), None).map_err(
                            |e| format!("Metal shader compilation failed ({label}):\n{}", e.localizedDescription()),
                        )?;
                        Ok((Shared(lib), t.elapsed().as_secs_f64() * 1000.0))
                    })
                })
                .collect();
        handles.into_iter().map(|h| h.join().expect("library compile thread panicked")).collect()
    });
    results.into_iter().map(|r| r.map(|(lib, ms)| (lib.0, ms))).collect()
}

/// Creates pipelines for `(library, function name, library label)` jobs, one thread each.
fn create_parallel(device: &Device, jobs: &[(&Library, String, &str)]) -> Vec<Result<(Pipeline, f64), String>> {
    let device = Shared(device);
    let results: Vec<Result<(Shared<Pipeline>, f64), String>> = std::thread::scope(|scope| {
        let handles: Vec<_> = jobs
            .iter()
            .map(|(lib, function, label)| {
                let (device, lib) = (&device, Shared(*lib));
                scope.spawn(move || {
                    let t = Instant::now();
                    let func = lib
                        .0
                        .newFunctionWithName(&NSString::from_str(function))
                        .ok_or_else(|| format!("not found in library '{label}'"))?;
                    let pso = device
                        .0
                        .newComputePipelineStateWithFunction_error(&func)
                        .map_err(|e| e.localizedDescription().to_string())?;
                    Ok((Shared(pso), t.elapsed().as_secs_f64() * 1000.0))
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("pipeline thread panicked")).collect()
    });
    results.into_iter().map(|r| r.map(|(pso, ms)| (pso.0, ms))).collect()
}
