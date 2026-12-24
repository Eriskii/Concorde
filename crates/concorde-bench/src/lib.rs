//! What the `perf`, `optcheck` and `optfuzz` tools share: paths, arguments, running programs.
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

pub const HOST: &str = "aarch64-apple-darwin";

pub fn root() -> PathBuf {
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../..")).canonicalize().expect("the workspace")
}

/// The file the GPU watchdog leaves after a runaway kernel (docs/GPU-SAFETY.md): nothing may start Concorde then.
pub fn gpu_tripped() -> bool {
    std::env::temp_dir().join("concorde-gpu.tripped").exists()
}

/// `PATH` with the toolchain's `rustc` and `cargo` in front.
pub fn tool_path() -> String {
    let path = std::env::var("PATH").unwrap_or_default();
    match Command::new("rustup").args(["which", "cargo"]).output() {
        Ok(o) if o.status.success() => {
            let cargo = PathBuf::from(String::from_utf8_lossy(&o.stdout).trim());
            format!("{}:{path}", cargo.parent().expect("a directory").display())
        }
        _ => path,
    }
}

/// `--name value` from the command line, else `default`.
pub fn arg(name: &str, default: &str) -> String {
    let args: Vec<String> = std::env::args().collect();
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned()).unwrap_or_else(|| default.to_string())
}

pub fn has(name: &str) -> bool {
    std::env::args().any(|a| a == name)
}

/// Runs `cmd` to its end: (exit code, stdout, stderr); -1 for a signal or a command that does not start.
pub fn run(cmd: &mut Command) -> (i32, String, String) {
    match cmd.stdin(Stdio::null()).output() {
        Ok(o) => (
            o.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&o.stdout).into_owned(),
            String::from_utf8_lossy(&o.stderr).into_owned(),
        ),
        Err(e) => (-1, String::new(), e.to_string()),
    }
}

/// The last `n` lines of a tool's output.
pub fn tail(s: &str, n: usize) -> String {
    let l: Vec<&str> = s.trim().lines().collect();
    l[l.len().saturating_sub(n)..].join("\n")
}

/// Calls `f` on every item, `jobs` at a time; the results in the items' order.
pub fn parallel<T: Sync, R: Send>(jobs: usize, items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let done: Vec<Mutex<Option<R>>> = items.iter().map(|_| Mutex::new(None)).collect();
    std::thread::scope(|s| {
        for _ in 0..jobs.min(items.len()) {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(item) = items.get(i) else { break };
                    *done[i].lock().unwrap() = Some(f(item));
                }
            });
        }
    });
    done.into_iter().map(|m| m.into_inner().unwrap().expect("every item ran")).collect()
}
