//! Device selection.
//!
//! `MTLCreateSystemDefaultDevice` spends about 55% of its time in SkyLight (a `tccd` XPC round trip and the
//! WindowServer connection), which a compute-only process never uses. `MTLCopyAllDevices` skips all that: device
//! creation takes 5.8 ms instead of 20.4 ms in a warm process (13 ms instead of 38 ms on an idle machine).

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLCopyAllDevices, MTLCreateSystemDefaultDevice, MTLDevice};

pub type Device = Retained<ProtocolObject<dyn MTLDevice>>;

/// Runtime-queried capabilities of the active Metal device (zero hardcoded chip constants).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuCaps {
    pub name: String,
    pub recommended_max_working_set_bytes: u64,
    pub max_buffer_bytes: usize,
    pub has_unified_memory: bool,
    pub max_threads_per_threadgroup: usize,
}

impl GpuCaps {
    pub fn query(device: &ProtocolObject<dyn MTLDevice>) -> Self {
        let tg = device.maxThreadsPerThreadgroup();
        Self {
            name: device.name().to_string(),
            recommended_max_working_set_bytes: device.recommendedMaxWorkingSetSize(),
            max_buffer_bytes: device.maxBufferLength(),
            has_unified_memory: device.hasUnifiedMemory(),
            max_threads_per_threadgroup: tg.width,
        }
    }
}

/// How well a device suits the compiler: unified memory counts most (the whole design shares buffers between CPU
/// and GPU), then a device that is not the low-power one. Apple Silicon has exactly one device, so this only
/// matters on Macs with several.
fn score(d: &ProtocolObject<dyn MTLDevice>) -> u32 {
    2 * d.hasUnifiedMemory() as u32 + (!d.isLowPower()) as u32
}

/// Whether a Metal device is paravirtualized or lacks unified memory (e.g. GitHub Actions `macos-15`
/// `Apple Paravirtual device` under `Virtualization.framework`).
#[inline]
pub fn is_paravirtual_name_or_memory(name: &str, has_unified_memory: bool) -> bool {
    !has_unified_memory || name.contains("Paravirtual")
}

/// Whether `d` is a paravirtualized or non-unified Metal device.
pub fn is_paravirtual_device(d: &ProtocolObject<dyn MTLDevice>) -> bool {
    is_paravirtual_name_or_memory(&d.name().to_string(), d.hasUnifiedMemory())
}

/// Test/CI hook (`CONCORDE_SIMULATE_HEADLESS_VM=1`) forcing `select_device` to report zero Metal devices.
#[inline]
pub(crate) fn simulate_headless_vm() -> bool {
    std::env::var_os("CONCORDE_SIMULATE_HEADLESS_VM").is_some_and(|v| v == "1")
}

/// Opt-in escape hatch (`CONCORDE_ALLOW_PARAVIRTUAL_GPU=1`) keeping optional GPU stages enabled on paravirtual VMs.
#[inline]
pub(crate) fn allow_paravirtual_gpu() -> bool {
    std::env::var_os("CONCORDE_ALLOW_PARAVIRTUAL_GPU").is_some_and(|v| v == "1")
}

/// Applies runtime policy for the selected `MTLDevice`:
/// - Physical Apple Silicon (`hasUnifiedMemory() == true && !name.contains("Paravirtual")`): zero change (`0.00 ns`).
/// - Paravirtualized CI VM: raises the default soft `CONCORDE_GPU_MAX_MS` ceiling to `10,000 ms` (when unset in env)
///   and disables optional GPU stages via `Capabilities::disable_gpu()` unless pinned or `CONCORDE_ALLOW_PARAVIRTUAL_GPU=1`,
///   while keeping the `MTLDevice` open for front-end `resolve`/`ty` shaders.
pub(crate) fn apply_device_policy(d: &ProtocolObject<dyn MTLDevice>) {
    if is_paravirtual_device(d) {
        crate::guard::note_paravirtual_device();
        if !concorde_cpu::Capabilities::global().pinned && !allow_paravirtual_gpu() {
            concorde_cpu::Capabilities::disable_gpu();
        }
    }
}

/// The best Metal device, from `MTLCopyAllDevices` (first of equals wins). Falls back to
/// `MTLCreateSystemDefaultDevice` if that lists none.
pub fn select_device() -> Result<Device, String> {
    if simulate_headless_vm() {
        return Err("No Apple Metal GPU device available (CONCORDE_SIMULATE_HEADLESS_VM=1)".to_string());
    }
    let all = MTLCopyAllDevices();
    if all.count() == 1 {
        return Ok(all.objectAtIndex(0));
    }
    let mut best: Option<(u32, Device)> = None;
    for i in 0..all.count() {
        let d = all.objectAtIndex(i);
        let s = score(&d);
        if best.as_ref().is_none_or(|(b, _)| s > *b) {
            best = Some((s, d));
        }
    }
    match best {
        Some((_, d)) => Ok(d),
        None => MTLCreateSystemDefaultDevice().ok_or_else(|| "No Apple Metal GPU device available".to_string()),
    }
}
