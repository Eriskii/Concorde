//! Crash reporting on fatal signals (`install`, called first thing in the driver's `main`) and before `main` when
//! `CONCORDE_CRASH_TRACE` is set (`install_early`).
//!
//! The rich report (signal, faulting address, thread, register state, frame-pointer walk and optional Mach exception
//! port) is macOS-only for now; other hosts keep the default signal action.

#[cfg(target_os = "macos")]
mod macos;
#[cfg(target_os = "macos")]
pub use macos::{install, install_early};

/// Installs the crash report (no-op: the report is macOS-only so far).
#[cfg(not(target_os = "macos"))]
pub fn install() {}

/// Installs the early crash report (no-op: the report is macOS-only so far).
#[cfg(not(target_os = "macos"))]
pub fn install_early() {}
