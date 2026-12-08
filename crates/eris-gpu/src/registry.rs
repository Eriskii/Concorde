//! Timing records for every library and pipeline compiled into a `MetalContext`.

use std::fmt;

/// Time spent creating one compute pipeline (GPU code generation happens here, not in the library compile).
#[derive(Debug, Clone)]
pub struct PipelineReport {
    pub name: String,
    pub create_ms: f64,
}

/// Compile and pipeline-creation times of one registered library.
#[derive(Debug, Clone)]
pub struct LibraryReport {
    pub label: String,
    pub source_bytes: usize,
    /// `newLibraryWithSource`: front-end compile of the MSL text to AIR.
    pub compile_ms: f64,
    pub pipelines: Vec<PipelineReport>,
}

impl LibraryReport {
    /// Sum of all pipeline creation times.
    pub fn pipelines_ms(&self) -> f64 {
        self.pipelines.iter().map(|p| p.create_ms).sum()
    }

    /// Library compile plus all pipeline creations: the figure the "< 1 s per library" rule applies to.
    pub fn total_ms(&self) -> f64 {
        self.compile_ms + self.pipelines_ms()
    }
}

impl fmt::Display for LibraryReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "{:<28} {:>8.1} ms total = {:>7.1} ms compile + {:>7.1} ms pipelines  ({} B source, {} kernels)",
            self.label,
            self.total_ms(),
            self.compile_ms,
            self.pipelines_ms(),
            self.source_bytes,
            self.pipelines.len()
        )?;
        for p in &self.pipelines {
            writeln!(f, "    {:<36} {:>7.1} ms", p.name, p.create_ms)?;
        }
        Ok(())
    }
}

/// Human-readable table of `libraries`, with a total line.
pub fn format_report(libraries: &[LibraryReport]) -> String {
    let mut out = String::new();
    for lib in libraries {
        out.push_str(&lib.to_string());
    }
    let total: f64 = libraries.iter().map(LibraryReport::total_ms).sum();
    out.push_str(&format!("{} libraries, {:.1} ms total\n", libraries.len(), total));
    out
}
