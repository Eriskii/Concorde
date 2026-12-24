//! Vectorization: 128-bit SIMD code from scalar loops and straight-line code.
pub mod target;

#[cfg(test)]
mod interp;
#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
mod neon_tests;
