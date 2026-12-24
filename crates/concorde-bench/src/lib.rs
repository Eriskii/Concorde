//! What the `perf`, `optcheck` and `optfuzz` tools share: paths, arguments, running programs.
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

pub mod libs;
pub mod project;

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

/// Ends the program unless the command line holds only `--name value` pairs with these names and these `flags` without a
/// value: a slip (or `--help`) must not start a long run with the defaults.
pub fn only_args(names: &[&str], flags: &[&str]) {
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let known = flags.contains(&a.as_str()) || (names.contains(&a.as_str()) && args.next().is_some());
        if !known {
            let what = if a == "--help" { String::new() } else { format!("cannot use `{a}`\n") };
            let alone = if flags.is_empty() { String::new() } else { format!("; without one: {}", flags.join(" ")) };
            eprintln!("{what}options, each with a value: {}{alone}", names.join(" "));
            std::process::exit(2);
        }
    }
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

/// `run`, but `cmd` is killed after `limit`, with its process group if it has one of its own: the exit code is -1 then,
/// and stderr says so at its end.
pub fn run_for(cmd: &mut Command, limit: Duration) -> (i32, String, String) {
    let mut child = match cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn() {
        Ok(c) => c,
        Err(e) => return (-1, String::new(), e.to_string()),
    };
    fn reader(mut from: impl Read + Send + 'static) -> JoinHandle<Vec<u8>> {
        std::thread::spawn(move || {
            let mut b = vec![];
            let _ = from.read_to_end(&mut b);
            b
        })
    }
    let (out, err) = (reader(child.stdout.take().expect("a pipe")), reader(child.stderr.take().expect("a pipe")));
    let t = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(None) if t.elapsed() < limit => std::thread::sleep(Duration::from_millis(5)),
            Ok(s) => break s,
            Err(_) => break None,
        }
    };
    if status.is_none() {
        // (There is no such group otherwise.)
        let _ = Command::new("kill").args(["-KILL", "--", &format!("-{}", child.id())]).stderr(Stdio::null()).status();
        let _ = child.kill();
        let _ = child.wait();
    }
    let text = |h: JoinHandle<Vec<u8>>| String::from_utf8_lossy(&h.join().unwrap_or_default()).into_owned();
    let (out, mut err) = (text(out), text(err));
    if status.is_none() {
        err += &format!("\nstopped after {} s", limit.as_secs());
    }
    (status.and_then(|s| s.code()).unwrap_or(-1), out, err)
}

/// A target by the tools' name for it (or its triple), and where its programs run: here (x86-64 macOS under Rosetta),
/// or with `ssh`, `<ssh_config>:<host>[:<container>]`, on a machine that sees our files under the same paths.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Target {
    pub name: String,
    pub triple: String,
    pub ssh: Option<String>,
}

impl Target {
    /// `linux-arm64` is colima's Linux VM, which must be started, and `linux-x64` a container there (`docker run -d --rm
    /// --platform linux/amd64 --name concorde-x64 --network none -v $PWD:$PWD debian:stable-slim sleep infinity`).
    pub fn new(name: &str) -> Target {
        let vm = || format!("{}/.colima/ssh_config:colima", std::env::var("HOME").expect("HOME"));
        let (name, triple, ssh) = match name {
            "arm64" | HOST => ("arm64", HOST, None),
            "x64" | "x86_64-apple-darwin" => ("x64", "x86_64-apple-darwin", None),
            "linux-arm64" | "aarch64-unknown-linux-gnu" => ("linux-arm64", "aarch64-unknown-linux-gnu", Some(vm())),
            "linux-x64" | "x86_64-unknown-linux-gnu" => {
                ("linux-x64", "x86_64-unknown-linux-gnu", Some(vm() + ":concorde-x64"))
            }
            t => (t, t, None),
        };
        Target { name: name.into(), triple: triple.into(), ssh }
    }

    /// The command that runs `exe`, a program built for this target, in `dir`. On another machine it is stopped there
    /// after `limit`, and a death by signal N is exit code 128 + N.
    pub fn command(&self, exe: &Path, dir: &Path, args: &[&str], env: &[(&str, &str)], limit: Duration) -> Command {
        let Some(ssh) = &self.ssh else {
            let mut c = Command::new(exe);
            c.current_dir(dir).args(args).envs(env.iter().copied());
            return c;
        };
        let quote = |s: &str| format!("'{}'", s.replace('\'', "'\\''"));
        let mut words: Vec<String> = env.iter().map(|(k, v)| quote(&format!("{k}={v}"))).collect();
        words.push(quote(&exe.display().to_string()));
        words.extend(args.iter().map(|a| quote(a)));
        let (dir, secs) = (quote(&dir.display().to_string()), limit.as_secs().max(1));
        // No core files (qemu writes them into the current folder). `timeout` and the shells say on their stderr when a
        // child was killed; only the program gets the real one.
        let run = quote(&format!("exec env {} 2>&3 3>&-", words.join(" ")));
        let script = |exec| {
            format!("ulimit -c 0; cd {dir} || exit; exec 3>&2 2>/dev/null; {exec}timeout -s KILL {secs} sh -c {run}")
        };
        let mut at = ssh.split(':');
        let mut c = Command::new("ssh");
        c.args(["-n", "-F", at.next().expect("an ssh configuration"), at.next().expect("a host")]);
        let run = match at.next() {
            Some(container) => format!("docker exec {container} sh -c {}", quote(&script("exec "))),
            None => script(""),
        };
        c.arg(run + "; exit $?");
        c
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

/// Keeps a build at `-O4` and above off the GPU only when explicitly disabled via `CONCORDE_SUPEROPT_GPU=0`.
/// By default live Metal GPU `-O4` runs normally (while still inheriting any explicit `CONCORDE_UNITS=no-gpu`
/// in the caller's environment). `mode` is an `-O` level without the dash (`O3`, `O4`).
pub fn no_gpu_for_superopt(c: &mut std::process::Command, mode: &str) {
    let disabled = std::env::var_os("CONCORDE_SUPEROPT_GPU").is_some_and(|v| v == "0");
    if disabled && mode.strip_prefix('O').and_then(|n| n.parse::<u32>().ok()).is_some_and(|n| n >= 4) {
        c.env("CONCORDE_UNITS", "no-gpu");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn superopt_uses_live_gpu_by_default_and_honors_explicit_opt_out() {
        let env_of = |c: &Command| -> Option<String> {
            c.get_envs()
                .find(|(k, _)| *k == "CONCORDE_UNITS")
                .and_then(|(_, v)| v.map(|s| s.to_string_lossy().into_owned()))
        };
        // By default (`CONCORDE_SUPEROPT_GPU` unset or != "0"), `-O4` must NOT force `CONCORDE_UNITS=no-gpu`.
        let mut c = Command::new("concorde");
        if std::env::var_os("CONCORDE_SUPEROPT_GPU").as_deref() != Some(std::ffi::OsStr::new("0")) {
            no_gpu_for_superopt(&mut c, "O4");
            assert_eq!(env_of(&c), None);
        }
        // Lower opt levels are never touched.
        let mut c3 = Command::new("concorde");
        no_gpu_for_superopt(&mut c3, "O3");
        assert_eq!(env_of(&c3), None);
    }
}
