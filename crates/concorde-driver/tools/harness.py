"""What the test harnesses and the measurement tools share: where things are, launching a process, and comparing a
program's output with rustc's build of it.

Imported by `tests/run_m1.py` and the tools beside this file (`sys.path` gets this directory).
"""
import os, re, shutil, statistics, subprocess, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
TESTS = os.path.join(ROOT, "crates", "concorde-driver", "tests")
# `CONCORDE_BIN=path` runs another concorde than the release build.
CONCORDE = os.path.abspath(os.environ.get("CONCORDE_BIN") or os.path.join(ROOT, "target", "release", "concorde"))
TRIP = os.path.join(os.environ.get("TMPDIR", "/tmp/"), "concorde-gpu.tripped")


def run(cmd, timeout=600, env=None, cwd=None):
    """Runs `cmd`: (exit status, or "timeout"; stdout; stderr; wall ms). `close_fds=False` makes subprocess use
    posix_spawn instead of fork + exec: a forked Python child can be hit by a thread an external injector starts in it
    just as it execs (crashes before `main`; codegen IR.md, "Launch reliability")."""
    t = time.perf_counter()
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=timeout, close_fds=False, env=env, cwd=cwd)
        return p.returncode, p.stdout, p.stderr, (time.perf_counter() - t) * 1e3
    except subprocess.TimeoutExpired:
        return "timeout", b"", b"", (time.perf_counter() - t) * 1e3


def text(b):
    return b.decode(errors="replace") if isinstance(b, bytes) else b


def launch_noise(err):
    """Whether stderr holds nothing but what the OS prints when a process fails at launch under load (macOS's objc
    runtime: `task_restartable_ranges_register failed ... service not supported`)."""
    return all("task_restartable_ranges_register" in l for l in text(err).strip().splitlines())


def died_at_launch(rc, err):
    """A process killed by a signal (or failing) with nothing on stderr but the OS's launch noise: retried by the
    callers, and said so, so a real failure is never hidden."""
    return isinstance(rc, int) and rc != 0 and launch_noise(err)


def thread_ids_out(b):
    """Text without the OS thread ids of panic messages (`thread 'main' (1234) panicked`)."""
    return re.sub(r"(thread '[^']*') \(\d+\)", r"\1", text(b))


def norm_err(b):
    """stderr without the OS thread ids of panic messages and without the frames of a backtrace (a panic during a panic
    prints one; addresses and symbol names are the build's own), nor the `at file:line` lines of backtrace frames,
    which come from DWARF."""
    return "\n".join(l for l in thread_ids_out(b).split("\n") if not re.match(r"^\s+(\d+:\s+0x|at )", l))


def first_diff(got, want, width=None):
    """The first line where `got` and `want` differ, as `line N: got .. want ..`; None if they are equal."""
    a, b = text(got).splitlines(), text(want).splitlines()
    for i in range(max(len(a), len(b))):
        x = a[i] if i < len(a) else "<none>"
        y = b[i] if i < len(b) else "<none>"
        if x != y:
            return "line %d: got %r want %r" % (i + 1, x[:width], y[:width])
    return None


def first_error(err, width=200):
    """The first line of a failed build's stderr that names an error (rustc's `error:` lines first), else its last."""
    lines = [l for l in text(err).splitlines() if l.strip()]
    errs = [l for l in lines if re.search(r"\berror(\[E\d+\])?:", l)] or [l for l in lines if "error" in l.lower()]
    return (errs[0] if errs else (lines[-1] if lines else "?")).strip()[:width]


def tool_path(name):
    """`cargo` or `rustc`: on PATH, else the active rustup toolchain's."""
    found = shutil.which(name)
    if found:
        return found
    p = subprocess.run(["rustup", "which", name], capture_output=True, text=True, close_fds=False).stdout.strip()
    return p or name


def cargo_env(target, concorde, **extra):
    """The environment of a `cargo build` into `target` with rustc or (`concorde`) Concorde as `$RUSTC`: 6 jobs, no
    colors, `RUSTC_BOOTSTRAP` and `CONCORDE_TRACE` cleared (a trace in `extra` sets it again)."""
    cargo = tool_path("cargo")
    env = dict(os.environ, CARGO_TARGET_DIR=target, CARGO_BUILD_JOBS="6", CARGO_TERM_COLOR="never")
    for k in ("RUSTC_BOOTSTRAP", "CONCORDE_TRACE", "RUSTC"):
        env.pop(k, None)
    env["PATH"] = os.path.dirname(cargo) + ":" + env.get("PATH", "")
    if concorde:
        env["RUSTC"] = CONCORDE
    env.update(extra)
    return env


def median(v):
    """The median of the values that are numbers (a failed run's NaN left out)."""
    v = [x for x in v if x == x]
    return statistics.median(v) if v else float("nan")
