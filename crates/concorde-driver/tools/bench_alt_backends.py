#!/usr/bin/env python3
"""bench_alt_backends.py: Tri-Metric benchmark comparing Concorde against rustc (LLVM/Cranelift) and fast linkers (ld-prime/ld64.lld/mold).

Measures three axes across each workload and backend/linker configuration:
  1. Clean Build Time (ms)      — fresh CARGO_TARGET_DIR deleted before every build
  2. Compiled Execution Time    — median wall time of the produced binary (with stdout parity check)
  3. Compiled Binary Size       — exact bytes, KiB, and MiB

Modes (selectable via --modes):
  rustc               LLVM + platform default linker (macOS ld-prime / ELF ld), prebuilt std
  rustc_lld           LLVM + ld64.lld (macOS) / rust-lld (ELF), prebuilt std
  rustc_mold          LLVM + mold (-Clink-arg=-fuse-ld=mold, ELF targets only)
  rustc_build_std     LLVM + platform default linker, -Zbuild-std=std,panic_unwind (no prebuilt std)
  cranelift           -Zcodegen-backend=cranelift + platform default linker, prebuilt std
  cranelift_lld       -Zcodegen-backend=cranelift + ld64.lld / lld, prebuilt std
  cranelift_mold      -Zcodegen-backend=cranelift + mold (ELF targets only)
  cranelift_build_std -Zcodegen-backend=cranelift -Zbuild-std=std,panic_unwind (no prebuilt std)
  concorde            Concorde default -O0 (no prebuilt std)
  concorde_fast       Concorde --fast (-C opt-level=fast, no prebuilt std)

Default 8-Crate Flagship Tri-Metric Lineup (--workloads):
  bevy (380-crate 3D Bevy 0.20.1), c80_rkyv, c30_serde_json (serde_derive + serde_json),
  c76_tokio, c22_regex, c20_regex_syntax, c17_indexmap, c10_hashbrown
Additional selectable workloads:
  hello_m3, probe_a (68-crate bevy_ecs 0.20.1)

Every build uses an isolated temporary directory under /tmp (or $TMPDIR) and deletes
its target directory immediately after measuring so disk usage stays flat.
"""

import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONCORDE = ROOT / "target" / "release" / "concorde"
TRIPWIRE = Path(os.environ.get("TMPDIR", "/tmp/")) / "concorde-gpu.tripped"

IS_MACOS = platform.system() == "Darwin"
HOST_TRIPLE = (
    "aarch64-apple-darwin"
    if IS_MACOS and platform.machine() == "arm64"
    else "x86_64-apple-darwin"
    if IS_MACOS
    else f"{platform.machine()}-unknown-linux-gnu"
)

MODE_LABELS = {
    "rustc": "rustc (LLVM + ld-prime, prebuilt std)" if IS_MACOS else "rustc (LLVM + ld, prebuilt std)",
    "rustc_lld": "rustc + lld (LLVM + ld64.lld, prebuilt std)" if IS_MACOS else "rustc + lld (LLVM + lld, prebuilt std)",
    "rustc_mold": "rustc + mold (LLVM + mold, prebuilt std)",
    "rustc_build_std": "rustc (LLVM -Zbuild-std, no prebuilt std)",
    "cranelift": "rustc + Cranelift (ld-prime, prebuilt std)" if IS_MACOS else "rustc + Cranelift (ld, prebuilt std)",
    "cranelift_lld": "rustc + Cranelift + lld (ld64.lld, prebuilt std)" if IS_MACOS else "rustc + Cranelift + lld (prebuilt std)",
    "cranelift_mold": "rustc + Cranelift + mold (prebuilt std)",
    "cranelift_build_std": "rustc + Cranelift (-Zbuild-std, no prebuilt std)",
    "concorde": "Concorde (default -O0, no prebuilt std)",
    "concorde_fast": "Concorde --fast (no prebuilt std)",
    "concorde_arm_linux": "Concorde (ARM: aarch64-unknown-linux-gnu)",
    "concorde_x86_linux": "Concorde (x86: x86_64-unknown-linux-gnu)",
    "concorde_x86_darwin": "Concorde (x86: x86_64-apple-darwin)",
}

CONCORDE_CROSS_TARGETS = {
    "concorde_arm_linux": "aarch64-unknown-linux-gnu",
    "concorde_x86_linux": "x86_64-unknown-linux-gnu",
    "concorde_x86_darwin": "x86_64-apple-darwin",
}

DEFAULT_MODES_MACOS = [
    "rustc_build_std",
    "rustc",
    "rustc_lld",
    "cranelift",
    "cranelift_lld",
    "cranelift_build_std",
    "concorde",
    "concorde_fast",
]

DEFAULT_MODES_ELF = [
    "rustc_build_std",
    "rustc",
    "rustc_lld",
    "rustc_mold",
    "cranelift",
    "cranelift_lld",
    "cranelift_mold",
    "cranelift_build_std",
    "concorde",
    "concorde_fast",
]

FLAGSHIP_WORKLOADS = [
    "bevy",
    "c80_rkyv",
    "c30_serde_json",
    "c76_tokio",
    "c22_regex",
    "c20_regex_syntax",
    "c17_indexmap",
    "c10_hashbrown",
]

ALL_WORKLOADS = FLAGSHIP_WORKLOADS + ["hello_m3", "probe_a"]

# Map workload key -> (source corpus dir name if any, compiled binary name)
WORKLOAD_META = {
    "bevy": (None, "probe_c1"),
    "c80_rkyv": ("c80_rkyv", "c80_rkyv"),
    "c30_serde_json": ("p02_serde_derive", "p02_serde_derive"),
    "c76_tokio": ("c76_tokio", "c76_tokio"),
    "c22_regex": ("c22_regex", "c22_regex"),
    "c20_regex_syntax": ("c20_regex_syntax", "c20_regex_syntax"),
    "c17_indexmap": ("c17_indexmap", "c17_indexmap"),
    "c10_hashbrown": ("c10_hashbrown", "c10_hashbrown"),
    "hello_m3": (None, "hello_m3"),
    "probe_a": (None, "probe_a"),
}

WORKLOAD_SRCS = {
    "bevy": r"""use bevy::app::ScheduleRunnerPlugin;
use bevy::prelude::*;

#[derive(Component)]
struct Vel(Vec3);

fn setup(mut commands: Commands) {
    let mut batch = Vec::with_capacity(20_000);
    for i in 0..20_000u32 {
        let f = i as f32;
        batch.push((
            Transform::from_xyz(f * 0.01, (i % 97) as f32 * 0.1, (i % 53) as f32 * -0.1),
            Vel(Vec3::new(0.25, -0.125, 0.5)),
        ));
    }
    commands.spawn_batch(batch);
}

fn tick_and_sum(mut q: Query<(&mut Transform, &Vel)>) {
    let rot = Quat::from_rotation_y(0.05);
    for _ in 0..4 {
        for (mut t, v) in &mut q {
            t.translation += v.0;
            t.rotation = (t.rotation * rot).normalize();
        }
    }
    let mut count = 0usize;
    let mut acc: i64 = 0;
    for (t, _) in &q {
        count += 1;
        acc = acc.wrapping_add((t.translation.x * 100.0) as i64);
        acc = acc.wrapping_add((t.translation.y * 100.0) as i64);
        acc = acc.wrapping_add((t.translation.z * 100.0) as i64);
    }
    println!("bevy_c1 entities={} acc={}", count, acc);
}

fn main() {
    App::new()
        .add_plugins(MinimalPlugins.set(ScheduleRunnerPlugin::run_once()))
        .add_systems(Startup, setup)
        .add_systems(Update, tick_and_sum)
        .run();
}
""",
    "c80_rkyv": r"""use rkyv::{Archive, Deserialize, Serialize, rancor::Error};

#[derive(Archive, Deserialize, Serialize, Debug, PartialEq)]
enum Kind {
    Point(i32, i32),
    Named { label: String, weight: u32 },
}

#[derive(Archive, Deserialize, Serialize, Debug, PartialEq)]
struct Scene {
    version: u32,
    items: Vec<Kind>,
    flags: [bool; 4],
}

fn main() {
    let mut items = Vec::with_capacity(32);
    for i in 0..32u32 {
        if i % 2 == 0 {
            items.push(Kind::Point(i as i32 * 7, -(i as i32 * 3)));
        } else {
            items.push(Kind::Named {
                label: format!("node_{i}"),
                weight: i * 11 + 5,
            });
        }
    }
    let scene = Scene {
        version: 8,
        items,
        flags: [true, false, true, true],
    };
    let mut checksum: u64 = 0;
    let mut total_bytes: usize = 0;
    for iter in 0..9_000usize {
        let bytes = rkyv::to_bytes::<Error>(&scene).unwrap();
        total_bytes = total_bytes.wrapping_add(bytes.len());
        let archived = rkyv::access::<ArchivedScene, Error>(&bytes).unwrap();
        checksum = checksum.wrapping_add(archived.version.to_native() as u64);
        for item in archived.items.iter() {
            match item {
                ArchivedKind::Point(x, y) => {
                    checksum = checksum.wrapping_add(x.to_native().wrapping_add(y.to_native()) as u64);
                }
                ArchivedKind::Named { label, weight } => {
                    checksum = checksum.wrapping_add(label.len() as u64 + weight.to_native() as u64);
                }
            }
        }
        if iter % 50 == 0 {
            let decoded = rkyv::deserialize::<Scene, Error>(archived).unwrap();
            checksum = checksum.wrapping_add(decoded.items.len() as u64);
        }
    }
    println!("rkyv={} bytes={}", checksum, total_bytes);
}
""",
    "c30_serde_json": r"""use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Debug, PartialEq)]
enum Payload {
    Metrics { cpu: u32, mem: u64, tags: Vec<String> },
    Event { code: i32, msg: String },
}

#[derive(Serialize, Deserialize, Debug, PartialEq)]
struct Record {
    id: u64,
    active: bool,
    score: f64,
    values: Vec<i32>,
    payload: Payload,
}

fn main() {
    let samples = [
        Record {
            id: 1001,
            active: true,
            score: 98.5,
            values: vec![1, -2, 3, 5, 8, 13, 21, 34],
            payload: Payload::Metrics {
                cpu: 84,
                mem: 2_457_600,
                tags: vec!["arm64".into(), "metal".into(), "concorde".into()],
            },
        },
        Record {
            id: 2002,
            active: false,
            score: -12.25,
            values: vec![42, 0, -99, 1024, 65535],
            payload: Payload::Event {
                code: 200,
                msg: "bootstrap stage fixed-point ok".into(),
            },
        },
    ];
    let mut acc: u64 = 0;
    let mut total_len: usize = 0;
    for i in 0..8_000usize {
        let s = serde_json::to_string(&samples[i & 1]).unwrap();
        total_len = total_len.wrapping_add(s.len());
        let back: Record = serde_json::from_str(&s).unwrap();
        acc = acc.wrapping_add(back.id);
        acc = acc.wrapping_add(back.values.len() as u64);
        match back.payload {
            Payload::Metrics { cpu, mem, tags } => {
                acc = acc.wrapping_add(cpu as u64 + mem + tags.len() as u64);
            }
            Payload::Event { code, msg } => {
                acc = acc.wrapping_add(code as u64 + msg.len() as u64);
            }
        }
    }
    println!("serde_json={} bytes={}", acc, total_len);
}
""",
    "c76_tokio": r"""use std::sync::Arc;
use tokio::sync::{Mutex, Notify, mpsc};

#[tokio::main(flavor = "current_thread")]
async fn main() {
    let (tx, mut rx) = mpsc::channel::<u64>(64);
    let acc = Arc::new(Mutex::new(0u64));
    let notify = Arc::new(Notify::new());

    let mut producers = Vec::new();
    for p in 0..4u64 {
        let tx = tx.clone();
        producers.push(tokio::spawn(async move {
            for i in 0..20_000u64 {
                tx.send((p + 1) * 100_000 + i).await.unwrap();
            }
        }));
    }
    drop(tx);

    let acc_c = acc.clone();
    let notify_c = notify.clone();
    let consumer = tokio::spawn(async move {
        let mut count = 0u64;
        while let Some(v) = rx.recv().await {
            let mut g = acc_c.lock().await;
            *g = g.wrapping_add(v);
            drop(g);
            count += 1;
            if count % 256 == 0 {
                notify_c.notify_one();
            }
        }
        notify_c.notify_one();
        count
    });

    let notify_w = notify.clone();
    let waiter = tokio::spawn(async move {
        let mut wakes = 0u64;
        for _ in 0..312 {
            notify_w.notified().await;
            wakes += 1;
        }
        wakes
    });

    for h in producers {
        h.await.unwrap();
    }
    let count = consumer.await.unwrap();
    let wakes = waiter.await.unwrap();
    let sum = *acc.lock().await;
    println!("tokio={} count={} wakes={}", sum, count, wakes);
}
""",
    "c10_hashbrown": r"""use hashbrown::HashMap;
fn main() {
    let mut m: HashMap<u64, u64> = HashMap::with_capacity(500_000);
    let mut x: u64 = 0x123456789abcdef0;
    for i in 0u64..500_000 {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        m.insert(x, i);
    }
    let mut sum: u64 = 0;
    let mut y: u64 = 0x123456789abcdef0;
    for _ in 0..500_000 {
        y = y.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        if let Some(&v) = m.get(&y) { sum = sum.wrapping_add(v); }
    }
    println!("hashbrown={} len={}", sum, m.len());
}
""",
    "c17_indexmap": r"""use indexmap::IndexMap;
fn main() {
    let mut m: IndexMap<u64, u64> = IndexMap::with_capacity(300_000);
    let mut x: u64 = 0x123456789abcdef0;
    for i in 0u64..300_000 {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        m.insert(x, i);
    }
    let mut sum: u64 = 0;
    let mut y: u64 = 0x123456789abcdef0;
    for _ in 0..300_000 {
        y = y.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        if let Some(&v) = m.get(&y) { sum = sum.wrapping_add(v); }
    }
    let mut isum: u64 = 0;
    for (&k, &v) in &m { isum = isum.wrapping_add(k ^ v); }
    println!("indexmap={} iter={} len={}", sum, isum, m.len());
}
""",
    "c20_regex_syntax": r"""fn main() {
    let pats = [
        r"(?i)^[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,10}$",
        r"(?m)^\s*(?:pub\s+)?fn\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*(?:<[^>]+>)?\s*\(",
        r"(?x)(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.(\d+))?(Z|[+-]\d{2}:\d{2})",
        r"(?:https?|ftp)://([a-zA-Z0-9.-]+)(?::(\d+))?(/[^\s?#]*)?(?:\?([^#\s]*))?",
        r"\[(?P<lvl>INFO|WARN|ERROR|DEBUG)\]\s+(?P<mod>[a-z_]+(?:::[a-z_]+)*):\s+(?P<msg>.+)",
    ];
    let mut acc: usize = 0;
    for i in 0..1_500 {
        let pat = pats[i % pats.len()];
        let hir = regex_syntax::parse(pat).unwrap();
        acc = acc.wrapping_add(hir.properties().minimum_len().unwrap_or(0));
        acc = acc.wrapping_add(hir.properties().explicit_captures_len());
    }
    println!("regex_syntax={}", acc);
}
""",
    "c22_regex": r"""use regex::Regex;
fn main() {
    let re = Regex::new(r"(?i)([a-z0-9._%+-]+)@([a-z0-9.-]+)\.([a-z]{2,8})").unwrap();
    let lines = [
        "contact alice.smith+dev@example.org for details",
        "no email address in this plain sentence at all",
        "cc bob_42@sub.domain.co.uk and carol@rust-lang.org",
        "timestamp 2026-12-14T17:00:00Z status=200 ok",
        "reply-to support.team99@concorde-compiler.dev now",
    ];
    let mut matches: usize = 0;
    let mut bytes: usize = 0;
    for i in 0..50_000 {
        let s = lines[i % lines.len()];
        for m in re.find_iter(s) {
            matches += 1;
            bytes += m.len();
        }
    }
    println!("regex={} bytes={}", matches, bytes);
}
""",
    "probe_a": r"""use bevy_ecs::prelude::*;

#[derive(Component)]
struct Pos(f32, f32);

#[derive(Component)]
struct Vel(f32, f32);

fn step(mut q: Query<(&mut Pos, &Vel)>) {
    for (mut p, v) in &mut q {
        p.0 += v.0;
        p.1 += v.1;
    }
}

fn main() {
    let mut world = World::new();
    for i in 0..5 {
        world.spawn((Pos(i as f32, 0.0), Vel(1.5, 2.0)));
    }
    let mut sched = Schedule::default();
    sched.add_systems(step);
    sched.run(&mut world);
    let mut sum = 0.0f32;
    let mut q = world.query::<&Pos>();
    for p in q.iter(&world) {
        sum += p.0 + p.1;
    }
    println!("bevy_ecs sum = {sum}");
}
""",
}

PROBE_C1_TOML = """[package]
name = "probe_c1"
version = "0.1.0"
edition = "2024"

[dependencies]
bevy = "=0.20.1"
"""

PROBE_A_TOML = """[package]
name = "probe_a"
version = "0.1.0"
edition = "2024"

[dependencies]
bevy_ecs = "=0.20.1"
"""

HELLO_M3_TOML = """[package]
name = "hello_m3"
version = "0.1.0"
edition = "2021"
"""


def check_tripwire(when: str) -> None:
    if TRIPWIRE.exists():
        print(f"FATAL: GPU tripwire set ({TRIPWIRE}) {when}; aborting.", file=sys.stderr, flush=True)
        sys.exit(3)


def discover_toolchain(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.exists():
            p = Path.home() / ".rustup" / "toolchains" / explicit
        if not (p / "bin" / "rustc").exists():
            raise SystemExit(f"error: toolchain not found at {p}")
        return p

    tc_root = Path.home() / ".rustup" / "toolchains"
    candidates = sorted(tc_root.glob("nightly*"), reverse=True)
    for tc in candidates:
        cb = list((tc / "lib" / "rustlib" / HOST_TRIPLE / "codegen-backends").glob("*cranelift*"))
        lld = tc / "lib" / "rustlib" / HOST_TRIPLE / "bin" / "rust-lld"
        if cb and lld.exists():
            return tc
    for tc in candidates:
        if (tc / "bin" / "rustc").exists():
            return tc
    raise SystemExit(f"error: no nightly toolchain with cranelift/rust-lld found under {tc_root}")


def make_env(toolchain: Path) -> dict[str, str]:
    env = os.environ.copy()
    base_path = "/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin"
    env["PATH"] = f"{toolchain / 'bin'}:{base_path}"
    env["CARGO_BUILD_JOBS"] = env.get("CARGO_BUILD_JOBS", "6")
    env.pop("RUSTFLAGS", None)
    env.pop("CARGO_ENCODED_RUSTFLAGS", None)
    env.pop("RUSTC", None)
    env.pop("RUSTC_WRAPPER", None)
    return env


def setup_lld_shim(toolchain: Path, scratch: Path) -> Path | None:
    rust_lld = toolchain / "lib" / "rustlib" / HOST_TRIPLE / "bin" / "rust-lld"
    if not rust_lld.exists():
        return None
    if IS_MACOS:
        shim = scratch / "ld64.lld"
        if shim.exists() or shim.is_symlink():
            shim.unlink()
        shim.symlink_to(rust_lld)
        return shim
    return rust_lld


def linker_flags(mode: str, lld_shim: Path | None) -> list[str]:
    if mode in ("rustc_lld", "cranelift_lld"):
        if IS_MACOS:
            if not lld_shim:
                raise RuntimeError("rust-lld not found in toolchain")
            return [f"-Clink-arg=--ld-path={lld_shim}"]
        return ["-Clink-arg=-fuse-ld=lld"]
    if mode in ("rustc_mold", "cranelift_mold"):
        if IS_MACOS:
            raise RuntimeError("mold is ELF-only (Linux/BSD); use ld64.lld on macOS")
        return ["-Clink-arg=-fuse-ld=mold"]
    return []


def mode_rustflags(mode: str, lld_shim: Path | None) -> list[str]:
    flags: list[str] = []
    if mode in ("cranelift", "cranelift_lld", "cranelift_mold", "cranelift_build_std"):
        flags.append("-Zcodegen-backend=cranelift")
    if mode == "concorde_fast":
        flags.extend(["-C", "opt-level=fast"])
    flags.extend(linker_flags(mode, lld_shim))
    return flags


def prepare_workload_dir(name: str, base: Path, env: dict[str, str]) -> Path:
    pdir = base / name
    (pdir / "src").mkdir(parents=True, exist_ok=True)
    if name == "hello_m3":
        (pdir / "Cargo.toml").write_text(HELLO_M3_TOML)
        shutil.copy2(ROOT / "examples" / "hello_m3.rs", pdir / "src" / "main.rs")
        return pdir
    if name in ("bevy", "probe_a"):
        (pdir / "Cargo.toml").write_text(PROBE_C1_TOML if name == "bevy" else PROBE_A_TOML)
        (pdir / "src" / "main.rs").write_text(WORKLOAD_SRCS[name])
        subprocess.run(
            ["cargo", "generate-lockfile", "--offline"],
            cwd=pdir,
            env=env,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        return pdir

    corpus_name, _ = WORKLOAD_META[name]
    assert corpus_name is not None
    src_dir = ROOT / "crates" / "concorde-driver" / "tests" / "cargo" / corpus_name
    shutil.copy2(src_dir / "Cargo.toml", pdir / "Cargo.toml")
    lock = src_dir / "Cargo.lock"
    if lock.exists():
        shutil.copy2(lock, pdir / "Cargo.lock")
    (pdir / "src" / "main.rs").write_text(WORKLOAD_SRCS[name])
    return pdir


def run_binary(bin_path: Path, run_iters: int) -> tuple[float, str, int]:
    times: list[float] = []
    out = ""
    launch_retries = 0
    for _ in range(run_iters):
        for attempt in range(2):
            t0 = time.perf_counter()
            proc = subprocess.run([str(bin_path)], capture_output=True, text=True)
            dt = (time.perf_counter() - t0) * 1000.0
            if proc.returncode == 0:
                times.append(dt)
                out = proc.stdout.strip()
                break
            if attempt == 0 and proc.returncode < 0:
                launch_retries += 1
                continue
            raise RuntimeError(
                f"{bin_path.name} failed (rc={proc.returncode}): stderr={proc.stderr.strip()!r}"
            )
    return statistics.median(times), out, launch_retries


def first_error_line(text: str, rc: int) -> str:
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("error:") or s.startswith("error["):
            return s
    tail = " ".join(text.strip().splitlines()[-3:])
    return f"build rc={rc}: {tail[:200]}"


def bench_one(
    workload: str,
    mode: str,
    pdir: Path,
    scratch: Path,
    toolchain: Path,
    concorde: Path,
    lld_shim: Path | None,
    build_runs: int,
    exec_runs: int,
) -> dict:
    is_concorde = mode in ("concorde", "concorde_fast") or mode in CONCORDE_CROSS_TARGETS
    cross_target = CONCORDE_CROSS_TARGETS.get(mode)
    if is_concorde:
        check_tripwire(f"before {workload}/{mode}")

    try:
        rflags = mode_rustflags(mode, lld_shim)
    except RuntimeError as e:
        return {"workload": workload, "mode": mode, "skipped": str(e)}

    _, bin_name = WORKLOAD_META[workload]
    build_times: list[float] = []
    bin_size = 0
    exec_ms: float | None = 0.0
    stdout = ""
    retries = 0

    for i in range(build_runs):
        tdir = scratch / f"t_{workload}_{mode}_{i}"
        if tdir.exists():
            shutil.rmtree(tdir, ignore_errors=True)
        tdir.mkdir(parents=True, exist_ok=True)
        try:
            env = make_env(toolchain)
            if workload == "hello_m3" and mode not in ("rustc_build_std", "cranelift_build_std"):
                out_bin = tdir / bin_name
                if is_concorde:
                    cmd = [str(concorde), "build", str(ROOT / "examples" / "hello_m3.rs"), "-o", str(out_bin)]
                    if cross_target:
                        cmd.extend(["--target", cross_target])
                    if mode == "concorde_fast":
                        cmd.append("--fast")
                else:
                    cmd = [
                        str(toolchain / "bin" / "rustc"),
                        "--edition",
                        "2021",
                        str(ROOT / "examples" / "hello_m3.rs"),
                        "-o",
                        str(out_bin),
                    ] + rflags
                t0 = time.perf_counter()
                proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
                dt = (time.perf_counter() - t0) * 1000.0
                if is_concorde:
                    check_tripwire(f"after {workload}/{mode} run {i}")
                if proc.returncode != 0:
                    return {
                        "workload": workload,
                        "mode": mode,
                        "error": first_error_line(proc.stderr or proc.stdout, proc.returncode),
                    }
                bin_path = out_bin
            else:
                env["CARGO_TARGET_DIR"] = str(tdir)
                if is_concorde:
                    env["RUSTC"] = str(concorde)
                    if rflags:
                        env["RUSTFLAGS"] = " ".join(rflags)
                    if cross_target:
                        cmd = ["cargo", "build", "--offline", "--target", cross_target]
                        bin_path = tdir / cross_target / "debug" / bin_name
                    else:
                        cmd = ["cargo", "build", "--offline"]
                        bin_path = tdir / "debug" / bin_name
                elif mode in ("rustc_build_std", "cranelift_build_std"):
                    env["RUSTC_BOOTSTRAP"] = "1"
                    if rflags:
                        env["RUSTFLAGS"] = " ".join(rflags)
                    cmd = [
                        "cargo",
                        "build",
                        "--offline",
                        "-Z",
                        "build-std=std,panic_unwind",
                        "--target",
                        HOST_TRIPLE,
                    ]
                    bin_path = tdir / HOST_TRIPLE / "debug" / bin_name
                else:
                    if rflags:
                        env["RUSTFLAGS"] = " ".join(rflags)
                    cmd = ["cargo", "build", "--offline"]
                    bin_path = tdir / "debug" / bin_name

                t0 = time.perf_counter()
                proc = subprocess.run(cmd, cwd=pdir, env=env, capture_output=True, text=True)
                dt = (time.perf_counter() - t0) * 1000.0
                if is_concorde:
                    check_tripwire(f"after {workload}/{mode} run {i}")
                if proc.returncode != 0:
                    err = first_error_line(proc.stderr or proc.stdout, proc.returncode)
                    if mode == "cranelift_build_std" and "not yet supported" in err:
                        return {"workload": workload, "mode": mode, "unsupported": err}
                    return {"workload": workload, "mode": mode, "error": err}

            build_times.append(dt)
            if i == build_runs - 1:
                bin_size = bin_path.stat().st_size
                if cross_target:
                    exec_ms = None
                    stdout = f"CROSS:{cross_target}"
                else:
                    exec_ms, stdout, retries = run_binary(bin_path, exec_runs)
        finally:
            shutil.rmtree(tdir, ignore_errors=True)

    return {
        "workload": workload,
        "mode": mode,
        "build_ms": statistics.median(build_times),
        "build_runs_ms": [round(x, 1) for x in build_times],
        "exec_ms": exec_ms,
        "size_bytes": bin_size,
        "stdout": stdout,
        "launch_retries": retries,
    }


def fmt_size(b: int) -> str:
    return f"{b:,} B ({b / 1024:.0f} KiB / {b / (1024 * 1024):.2f} MiB)"


def main() -> int:
    ap = argparse.ArgumentParser(description="Tri-Metric benchmark: Concorde vs rustc/LLVM/Cranelift + ld-prime/lld/mold")
    ap.add_argument("--workloads", nargs="+", default=FLAGSHIP_WORKLOADS, choices=ALL_WORKLOADS)
    ap.add_argument(
        "--modes",
        nargs="+",
        default=DEFAULT_MODES_MACOS if IS_MACOS else DEFAULT_MODES_ELF,
        choices=list(MODE_LABELS.keys()),
    )
    ap.add_argument("--runs", type=int, default=3, help="Clean build iterations per normal workload (default: 3)")
    ap.add_argument(
        "--heavy-runs",
        type=int,
        default=1,
        help="Clean build iterations for -Zbuild-std, bevy, and probe_a (default: 1)",
    )
    ap.add_argument("--exec-runs", type=int, default=5, help="Execution iterations per compiled binary (default: 5)")
    ap.add_argument("--toolchain", default=None, help="Nightly rustup toolchain path or name")
    ap.add_argument("--concorde", default=str(DEFAULT_CONCORDE), help="Path to Concorde binary")
    ap.add_argument("--json", dest="json_out", default=None, help="Optional path to write raw JSON results")
    args = ap.parse_args()

    toolchain = discover_toolchain(args.toolchain)
    concorde = Path(args.concorde).resolve()
    if any(m.startswith("concorde") for m in args.modes) and not concorde.exists():
        print(f"error: concorde binary not found at {concorde}", file=sys.stderr)
        return 2

    rustc_ver = subprocess.check_output([str(toolchain / "bin" / "rustc"), "-V"], text=True).strip()
    print(f"Host: {HOST_TRIPLE} | Toolchain: {toolchain.name} ({rustc_ver})", flush=True)
    print(f"Concorde: {concorde} | Workloads: {', '.join(args.workloads)}", flush=True)
    print(f"Modes: {', '.join(args.modes)}", flush=True)

    scratch = Path(tempfile.mkdtemp(prefix="concorde_alt_bench_"))
    all_results: list[dict] = []
    any_fail = False
    try:
        lld_shim = setup_lld_shim(toolchain, scratch)
        env0 = make_env(toolchain)
        for wl in args.workloads:
            pdir = prepare_workload_dir(wl, scratch / "workloads", env0)
            print(f"\n### {wl}", flush=True)
            print("| Backend / Linker | Clean Build (ms) | Exec Time (ms) | Binary Size | Parity |", flush=True)
            print("|---|---:|---:|---|---|", flush=True)
            ref_out: str | None = None
            for mode in args.modes:
                is_heavy = mode in ("rustc_build_std", "cranelift_build_std") or wl in ("bevy", "probe_a")
                b_runs = args.heavy_runs if is_heavy else args.runs
                e_runs = min(args.exec_runs, 3) if wl in ("bevy", "probe_a") else args.exec_runs
                res = bench_one(wl, mode, pdir, scratch, toolchain, concorde, lld_shim, b_runs, e_runs)
                all_results.append(res)
                label = MODE_LABELS[mode]
                if "skipped" in res:
                    print(f"| {label} | SKIP | — | — | {res['skipped']} |", flush=True)
                    continue
                if "unsupported" in res:
                    print(f"| {label} | N/A | — | — | UNSUPPORTED (`{res['unsupported'][:90]}`) |", flush=True)
                    continue
                if "error" in res:
                    any_fail = True
                    msg = res["error"].replace("\n", " ")[:140]
                    print(f"| {label} | ERROR | — | — | `{msg}` |", flush=True)
                    continue
                if res["exec_ms"] is None:
                    print(
                        f"| {label} | **{res['build_ms']:.1f}** | — (cross) | {fmt_size(res['size_bytes'])} | OK (cross) |",
                        flush=True,
                    )
                    continue
                if ref_out is None:
                    ref_out = res["stdout"]
                parity = res["stdout"] == ref_out
                if not parity:
                    any_fail = True
                retry_note = f" ({res['launch_retries']} retry)" if res["launch_retries"] else ""
                print(
                    f"| {label} | **{res['build_ms']:.1f}** | {res['exec_ms']:.1f} | {fmt_size(res['size_bytes'])} | {'OK' if parity else 'MISMATCH'}{retry_note} |",
                    flush=True,
                )
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(all_results, indent=2))
        print(f"\nWrote JSON results to {args.json_out}", flush=True)

    return 1 if any_fail else 0


if __name__ == "__main__":
    sys.exit(main())
