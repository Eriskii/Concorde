//! Run a child process with a timeout and bounded output capture; plus a bounded parallel map.

use std::io::Read;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

unsafe extern "C" {
    fn kill(pid: i32, sig: i32) -> i32;
}

/// Hard cap on concurrent rustc processes (the machine must not run out of memory).
pub const MAX_JOBS: usize = 8;
/// Captured bytes kept per stream; the rest is drained and dropped.
const MAX_CAPTURE: usize = 4 << 20;

#[derive(Clone, Debug, Default)]
pub struct Captured {
    /// Exit code; None when killed by a signal or when the process could not be run.
    pub status: Option<i32>,
    pub signal: Option<i32>,
    pub stdout: String,
    pub stderr: String,
    pub timed_out: bool,
    pub millis: u64,
    /// Set when the process could not be spawned.
    pub spawn_error: Option<String>,
}

impl Captured {
    pub fn success(&self) -> bool {
        self.status == Some(0)
    }
}

fn drain(mut r: impl Read + Send + 'static) -> std::thread::JoinHandle<Vec<u8>> {
    std::thread::spawn(move || {
        let mut out = Vec::new();
        let mut buf = [0u8; 16 * 1024];
        loop {
            match r.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    if out.len() < MAX_CAPTURE {
                        let take = n.min(MAX_CAPTURE - out.len());
                        out.extend_from_slice(&buf[..take]);
                    }
                }
            }
        }
        out
    })
}

/// Run `cmd` (stdin closed, own process group) and kill the group when `timeout` passes.
pub fn run(cmd: &mut Command, timeout: Duration) -> Captured {
    let start = Instant::now();
    cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).process_group(0);
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return Captured { spawn_error: Some(e.to_string()), ..Default::default() },
    };
    let pid = child.id() as i32;
    let out_t = drain(child.stdout.take().unwrap());
    let err_t = drain(child.stderr.take().unwrap());
    let mut timed_out = false;
    let mut sleep = Duration::from_micros(200);
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break Some(st),
            Ok(None) => {}
            Err(_) => break None,
        }
        if start.elapsed() >= timeout {
            timed_out = true;
            break None;
        }
        std::thread::sleep(sleep);
        sleep = (sleep * 2).min(Duration::from_millis(10));
    };
    // Kill the whole group: on timeout, and to reap stray grandchildren holding the pipes open.
    unsafe {
        kill(-pid, 9);
    }
    let status = status.or_else(|| child.wait().ok());
    let stdout = out_t.join().unwrap_or_default();
    let stderr = err_t.join().unwrap_or_default();
    Captured {
        status: status.and_then(|s| s.code()),
        signal: status.and_then(|s| s.signal()),
        stdout: String::from_utf8_lossy(&stdout).into_owned(),
        stderr: String::from_utf8_lossy(&stderr).into_owned(),
        timed_out,
        millis: start.elapsed().as_millis() as u64,
        spawn_error: None,
    }
}

/// Progress line on stderr, at most every two seconds.
pub struct Progress {
    label: String,
    total: usize,
    done: AtomicUsize,
    start: Instant,
    last: Mutex<Instant>,
}

impl Progress {
    pub fn new(label: &str, total: usize) -> Progress {
        let now = Instant::now();
        Progress { label: label.to_string(), total, done: AtomicUsize::new(0), start: now, last: Mutex::new(now) }
    }

    pub fn tick(&self) {
        let done = self.done.fetch_add(1, Ordering::Relaxed) + 1;
        let mut last = self.last.lock().unwrap();
        if done == self.total || last.elapsed() >= Duration::from_secs(2) {
            *last = Instant::now();
            let secs = self.start.elapsed().as_secs_f64();
            let eta = if done > 0 { secs / done as f64 * (self.total - done) as f64 } else { 0.0 };
            eprintln!("[{}] {done}/{} ({secs:.0}s elapsed, ~{eta:.0}s left)", self.label, self.total);
        }
    }
}

/// Map `f` over `items` on at most `jobs` threads (clamped to `MAX_JOBS`), keeping input order.
pub fn par_map<T: Sync, R: Send>(items: &[T], jobs: usize, label: &str, f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let jobs = jobs.clamp(1, MAX_JOBS).min(items.len().max(1));
    let next = AtomicUsize::new(0);
    let results: Mutex<Vec<Option<R>>> = Mutex::new((0..items.len()).map(|_| None).collect());
    let progress = Progress::new(label, items.len());
    std::thread::scope(|s| {
        for _ in 0..jobs {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= items.len() {
                        break;
                    }
                    let r = f(&items[i]);
                    results.lock().unwrap()[i] = Some(r);
                    progress.tick();
                }
            });
        }
    });
    results.into_inner().unwrap().into_iter().map(|r| r.expect("worker finished")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn captures_and_times_out() {
        let r = run(Command::new("sh").args(["-c", "echo out; echo err >&2; exit 3"]), Duration::from_secs(10));
        assert_eq!((r.status, r.stdout.as_str(), r.stderr.as_str()), (Some(3), "out\n", "err\n"));
        let r = run(Command::new("sh").args(["-c", "sleep 30 & sleep 30"]), Duration::from_millis(200));
        assert!(r.timed_out && r.millis < 5000);
        let r = run(Command::new("sh").args(["-c", "kill -SEGV $$"]), Duration::from_secs(10));
        assert_eq!((r.status, r.signal), (None, Some(11)));
    }

    #[test]
    fn par_map_keeps_order() {
        let items: Vec<u32> = (0..50).collect();
        assert_eq!(par_map(&items, 4, "t", |x| x * 2), (0..50).map(|x| x * 2).collect::<Vec<_>>());
    }
}
