//! Device diagnostics for hosts without the Metal backend: no GPU devices are listed.

/// Rich read-only diagnostic snapshot of a GPU device (same fields as the Metal backend).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceDiagnostics {
    pub name: String,
    pub has_unified_memory: bool,
    pub is_low_power: bool,
    pub is_removable: bool,
    pub is_headless: bool,
    pub recommended_max_working_set_bytes: u64,
    pub max_buffer_bytes: usize,
    pub max_threadgroup_memory_bytes: usize,
    pub max_threads_per_threadgroup: [usize; 3],
    pub is_paravirtual: bool,
    pub families: Vec<&'static str>,
}

/// Returns no devices: the host has no Metal backend.
pub fn all_device_diagnostics() -> Vec<DeviceDiagnostics> {
    Vec::new()
}

/// Runtime-queried capabilities of the active GPU device (same fields as the Metal backend).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuCaps {
    pub name: String,
    pub recommended_max_working_set_bytes: u64,
    pub max_buffer_bytes: usize,
    pub has_unified_memory: bool,
    pub max_threads_per_threadgroup: usize,
}

/// Whether a device is paravirtualized or lacks unified memory (kept for callers that only need the name check).
#[inline]
pub fn is_paravirtual_name_or_memory(name: &str, has_unified_memory: bool) -> bool {
    !has_unified_memory || name.contains("Paravirtual")
}
