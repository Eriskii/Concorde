"""What the test harnesses and the measurement tools share: where things are, launching a process, and comparing a
program's output with rustc's build of it.

Imported by `tests/run_m1.py` and the tools beside this file (`sys.path` gets this directory).
"""
import glob, hashlib, os, re, shlex, shutil, statistics, subprocess, time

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
    """Whether stderr holds nothing but what a process that dies at launch may print: macOS's objc runtime under load
    (`task_restartable_ranges_register failed ... service not supported`), and Concorde's note that it waits for the GPU
    lock (a program on this machine injects threads into new processes, which now and then crash in their first
    milliseconds: `extMods` in the crash report)."""
    noise = ("task_restartable_ranges_register", "another process holds the GPU lock")
    return all(any(n in l for n in noise) for l in text(err).strip().splitlines())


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


def sha256_file(path):
    """Computes the hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def find_tool(name):
    """Locates a CLI tool (`cargo`, `rustc`, `docker`, ...) via `tool_path`, rustup, cargo, and Homebrew bins."""
    p = tool_path(name)
    if os.path.isfile(p):
        return p
    home = os.path.expanduser("~")
    for d in (
        os.path.join(home, ".rustup", "toolchains", "stable-aarch64-apple-darwin", "bin"),
        os.path.join(home, ".cargo", "bin"),
        "/opt/homebrew/bin",
        "/usr/local/bin",
    ):
        cand = os.path.join(d, name)
        if os.path.isfile(cand):
            return cand
    return shutil.which(name) or p


def find_llvm_tool(name):
    """Locates an LLVM tool (`llvm-readobj`, `llvm-objdump`, `llvm-ar`) on PATH, active/installed rustup toolchains, or Homebrew."""
    found = shutil.which(name)
    if found:
        return found
    rc, out, _, _ = run([find_tool("rustc"), "--print", "sysroot"], timeout=15)
    if rc == 0:
        for p in glob.glob(os.path.join(text(out).strip(), "lib", "rustlib", "*", "bin", name)):
            if os.path.isfile(p):
                return p
    home = os.path.expanduser("~")
    for p in sorted(
        glob.glob(os.path.join(home, ".rustup", "toolchains", "*", "lib", "rustlib", "*", "bin", name)),
        reverse=True,
    ):
        if os.path.isfile(p):
            return p
    for d in ("/opt/homebrew/opt/llvm/bin", "/usr/local/opt/llvm/bin"):
        cand = os.path.join(d, name)
        if os.path.isfile(cand):
            return cand
    return name


def clean_concorde_env(**extra):
    """Clean environment for direct Concorde/Cargo verification runs (strips RUSTC/trace/target overrides)."""
    env = dict(os.environ)
    for k in (
        "CONCORDE_SYSROOT", "CONCORDE_TRACE", "CONCORDE_CG",
        "RUSTC", "RUSTC_WRAPPER", "RUSTC_BOOTSTRAP", "CARGO_TARGET_DIR",
    ):
        env.pop(k, None)
    cargo_dir = os.path.dirname(os.path.abspath(find_tool("cargo")))
    env["PATH"] = cargo_dir + ":" + env.get("PATH", "")
    env.update(extra)
    return env


def verify_disasm(path, objdump=None, timeout=120):
    """Disassembles `path` with `llvm-objdump -d`, asserting zero `<unknown>` instructions; returns instruction count."""
    rc, dout, derr, _ = run([objdump or find_llvm_tool("llvm-objdump"), "-d", "--no-show-raw-insn", path], timeout=timeout)
    if rc != 0:
        raise RuntimeError(f"llvm-objdump failed on {path}: {first_error(derr)}\n{text(derr)[:600]}")
    dis = text(dout)
    if "<unknown>" in dis:
        bad = next(l for l in dis.splitlines() if "<unknown>" in l)
        raise RuntimeError(f"{path}: <unknown> instruction in disassembly: {bad.strip()}")
    n_insns = sum(1 for l in dis.splitlines() if re.match(r"^\s*[0-9a-f]+:\s+\S+", l))
    if n_insns == 0:
        raise RuntimeError(f"{path}: llvm-objdump decoded 0 instructions")
    return n_insns


def inspect_elf_headers(
    path, *, fmt, machine, expect_type="SharedObject (0x3)", expect_interp=None,
    expect_needed=(), expect_eh_frame=False, readobj=None,
):
    """Validates an ELF64 little-endian binary's headers, segments, PT_INTERP, DT_NEEDED, and Entry; returns entry addr."""
    with open(path, "rb") as f:
        hdr = f.read(20)
    if len(hdr) < 20 or hdr[:4] != b"\x7fELF" or hdr[4] != 2 or hdr[5] != 1:
        raise RuntimeError(f"{path}: expected ELF64 little-endian binary (magic={hdr[:4]!r})")
    rc, out, err, _ = run(
        [readobj or find_llvm_tool("llvm-readobj"), "--file-header", "--program-headers", "--sections", "--dynamic-table", path],
        timeout=60,
    )
    if rc != 0:
        raise RuntimeError(f"llvm-readobj failed on {path}: {first_error(err)}\n{text(err)[:600]}")
    ro = text(out)
    if fmt not in ro or machine not in ro:
        raise RuntimeError(f"{path}: expected {fmt} / {machine} in llvm-readobj")
    if expect_type not in ro:
        raise RuntimeError(f"{path}: expected ELF type {expect_type!r} in llvm-readobj")
    if "PT_LOAD" not in ro:
        raise RuntimeError(f"{path}: missing PT_LOAD segment")
    m_entry = re.search(r"Entry:\s*(0x[0-9a-fA-F]+)", ro)
    if not m_entry or int(m_entry.group(1), 16) == 0:
        raise RuntimeError(f"{path}: invalid or zero Entry address")
    if expect_interp is None:
        for seg in ("PT_INTERP", "PT_DYNAMIC"):
            if seg in ro:
                raise RuntimeError(f"{path}: unexpected {seg} in bare-metal ELF")
    else:
        for seg in ("PT_INTERP", "PT_DYNAMIC"):
            if seg not in ro:
                raise RuntimeError(f"{path}: missing {seg}")
        with open(path, "rb") as f:
            raw = f.read()
        if expect_interp.encode() not in raw:
            raise RuntimeError(f"{path}: missing PT_INTERP string {expect_interp!r}")
        for lib in expect_needed:
            if f"Shared library: [{lib}]" not in ro:
                raise RuntimeError(f"{path}: missing DT_NEEDED {lib!r}")
    if expect_eh_frame:
        for seg in ("PT_GNU_EH_FRAME", "PT_GNU_STACK"):
            if seg not in ro:
                raise RuntimeError(f"{path}: missing {seg}")
    return int(m_entry.group(1), 16)


def find_cargo_output(target_dir, triple, proj=None):
    """Locates the compiled binary inside `<target_dir>/<triple>/debug`."""
    bin_dir = os.path.join(target_dir, triple, "debug")
    if not os.path.isdir(bin_dir):
        return None
    if proj:
        exact = os.path.join(bin_dir, proj)
        if os.path.isfile(exact):
            return exact
    cands = sorted(
        os.path.join(bin_dir, f)
        for f in os.listdir(bin_dir)
        if os.path.isfile(os.path.join(bin_dir, f)) and "." not in f
    )
    return cands[0] if cands else None


def opt_args():
    """(concorde's, rustc's) extra build arguments from `CONCORDE_TEST_OPT` (`O1`..`O4`, `Os`, `Oz`; unset: both
    compilers' defaults) and `CONCORDE_TEST_TARGET` (Concorde's target only: rustc's native build is the reference; use a
    target whose programs run here, `x86_64-apple-darwin` under Rosetta). `-O4` searches for a second at most."""
    mode, target = os.environ.get("CONCORDE_TEST_OPT"), os.environ.get("CONCORDE_TEST_TARGET")
    mine, ref = [], []
    if mode:
        mine = ["-" + mode] + (["--superopt-budget", "1s"] if mode == "O4" else [])
        ref = ["-C", "opt-level=" + {"O4": "3"}.get(mode, mode[1:])]
    if target:
        mine += ["--target", target]
    return mine, ref


def run_built(exe, args=(), timeout=20, env=None, cwd=None):
    """Runs a program Concorde built. With `CONCORDE_TEST_SSH=<ssh_config>:<host>[:<container>]` it runs on that host (or
    in its docker container), which sees this machine's files under the same paths: colima's Linux VM, for Linux
    `CONCORDE_TEST_TARGET`s. `env` is then passed by its differences from ours, a death by a signal is reported as
    subprocess does (`-N`, the shell says 128+N), and a program that runs too long is stopped there."""
    ssh = os.environ.get("CONCORDE_TEST_SSH")
    if not ssh:
        return run([exe] + list(args), timeout, env=env, cwd=cwd)
    config, host, container = (ssh.split(":") + [""])[:3]
    extra = ["%s=%s" % kv for kv in (env or {}).items() if os.environ.get(kv[0]) != kv[1]]
    prog = shlex.join(["env"] + extra + [os.path.abspath(exe)] + list(args))
    # No core files (qemu writes them into the current folder). `timeout` and the shells say on their stderr when a child
    # was killed; only the program gets the real one.
    cmd = "ulimit -c 0; cd %s || exit; exec 3>&2 2>/dev/null; %stimeout -s KILL %s sh -c %s" % (
        shlex.quote(cwd or os.getcwd()), "exec " if container else "", timeout, shlex.quote("exec %s 2>&3 3>&-" % prog))
    if container:
        cmd = shlex.join(["docker", "exec", container, "sh", "-c", cmd])
    cmd += "; exit $?"
    for _ in range(5):
        rc, out, err, ms = run(["ssh", "-n", "-F", config, host, cmd], timeout + 20)
        # A signal here killed ssh, not the program: a launch crash (`launch_noise`).
        if not (isinstance(rc, int) and rc < 0):
            break
    if rc == 137 and ms >= timeout * 1e3:
        return "timeout", b"", b"", ms
    if container:
        # The emulator's note about a program killed by a signal.
        err = re.sub(rb"(?m)^qemu: uncaught target signal .*\n?", b"", err)
    return (128 - rc if isinstance(rc, int) and 128 < rc < 160 else rc), out, err, ms
