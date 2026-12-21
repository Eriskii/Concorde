//! Hardware & fastpath diagnostic harness: `concorde --chip-test [file.rs] [-o report.txt | --out report.txt]`.
//!
//! Designed for testing Concorde on any Apple Silicon chip (M1..M5, Base/Pro/Max/Ultra, or paravirtualized macOS VM):
//! collects system/CPU/memory/OS/Metal diagnostics, runs Metal primitive & CPU SIMD micro-parity checks, executes an
//! isolated 14-probe fastpath & cross-target matrix, checks output parity against `cpu-scalar-only`, and writes a
//! single self-contained `.txt` debug report. Zero overhead (`0.00 ms`) on normal builds.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// Parsed arguments for `concorde --chip-test` / `concorde chip-test`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ChipTestArgs {
    pub file: Option<PathBuf>,
    pub out: Option<PathBuf>,
    pub no_cross: bool,
}

/// Whether `args` invokes chip-test mode (`concorde --chip-test ...`, `concorde --chip-test=...`, `concorde chip-test`).
pub fn is_requested(args: &[String]) -> bool {
    args.get(1)
        .is_some_and(|a| a == "chip-test" || a == "--chip-test" || a.starts_with("--chip-test="))
}

/// Parses `concorde [--chip-test[=OUT] | chip-test] [file.rs] [-o OUT | --out OUT | --out=OUT] [--no-cross]`.
pub fn parse_args(args: &[String]) -> Result<ChipTestArgs, String> {
    let mut parsed = ChipTestArgs::default();
    let Some(first) = args.get(1) else {
        return Err("missing chip-test flag".into());
    };
    if let Some(path) = first.strip_prefix("--chip-test=") {
        if path.is_empty() {
            return Err("--chip-test= requires an output report path".into());
        }
        parsed.out = Some(PathBuf::from(path));
    }
    let mut i = 2;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "-o" || a == "--out" {
            i += 1;
            let Some(val) = args.get(i) else {
                return Err(format!("{a} requires an output report path"));
            };
            parsed.out = Some(PathBuf::from(val));
        } else if let Some(val) = a.strip_prefix("--out=") {
            if val.is_empty() {
                return Err("--out= requires an output report path".into());
            }
            parsed.out = Some(PathBuf::from(val));
        } else if a == "--no-cross" {
            parsed.no_cross = true;
        } else if a == "-h" || a == "--help" {
            return Err("usage: concorde --chip-test [file.rs] [-o report.txt | --out report.txt] [--no-cross]".into());
        } else if a.starts_with('-') {
            return Err(format!("unknown --chip-test option `{a}`"));
        } else if parsed.file.is_none() {
            parsed.file = Some(PathBuf::from(a));
        } else {
            return Err(format!("unexpected extra positional argument `{a}`"));
        }
        i += 1;
    }
    Ok(parsed)
}

/// Built-in self-verifying stress program exercising `std`, collections, HRTB binders, associated type projections,
/// closures, trait objects, `catch_unwind` + RAII drops, multi-threading + `thread_local!`, `i128`/`f64`, and recursion.
const STRESS_PROGRAM: &str = r#"
use std::cell::Cell;
use std::collections::{BTreeMap, HashMap};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

trait Mapper {
    type Out;
    fn map_val(&self, x: u64) -> Self::Out;
}

struct Scale(u64);
impl Mapper for Scale {
    type Out = u64;
    fn map_val(&self, x: u64) -> Self::Out {
        x.wrapping_mul(self.0).wrapping_add(7)
    }
}

fn apply_mapped<M: Mapper<Out = u64>>(m: &M, xs: &[u64]) -> u64 {
    xs.iter().fold(0u64, |acc, &x| acc.wrapping_add(m.map_val(x)))
}

trait DynOp {
    fn eval(&self, x: i64) -> i64;
}
struct AddOp(i64);
struct MulOp(i64);
impl DynOp for AddOp {
    fn eval(&self, x: i64) -> i64 { x + self.0 }
}
impl DynOp for MulOp {
    fn eval(&self, x: i64) -> i64 { x * self.0 }
}

fn hrtb_apply(f: for<'a> fn(&'a u8) -> &'a u8, bytes: &[u8]) -> u64 {
    bytes.iter().map(|b| *f(b) as u64).sum()
}
fn id_byte<'a>(x: &'a u8) -> &'a u8 { x }

fn fib(n: u32) -> u64 {
    if n <= 1 { n as u64 } else { fib(n - 1) + fib(n - 2) }
}

static DROPS: AtomicUsize = AtomicUsize::new(0);
struct Guard;
impl Drop for Guard {
    fn drop(&mut self) {
        DROPS.fetch_add(1, Ordering::SeqCst);
    }
}

#[inline(never)]
fn panic_inner() {
    let _g1 = Guard;
    let _g2 = Guard;
    panic!("chip-test-unwind");
}

thread_local! {
    static TLS_ACC: Cell<u64> = const { Cell::new(11) };
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h = (h ^ b as u64).wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn main() {
    let mut v: Vec<u64> = (1..=32).collect();
    let mapped = apply_mapped(&Scale(3), &v);

    let mut hm: HashMap<String, u64> = HashMap::new();
    let mut bm: BTreeMap<u64, u64> = BTreeMap::new();
    for i in 1u64..=16 {
        hm.insert(format!("k{i:02}"), i * i);
        bm.insert(i, i * i * i);
    }
    let hm_sum: u64 = (1u64..=16).map(|i| hm[&format!("k{i:02}")]).sum();
    let bm_sum: u64 = bm.values().copied().sum();

    let ops: Vec<Box<dyn DynOp>> = vec![Box::new(AddOp(5)), Box::new(MulOp(3)), Box::new(AddOp(-2))];
    let dyn_val = ops.iter().fold(10i64, |acc, op| op.eval(acc));

    let mut cl_acc = 0u64;
    let mut bump = |x: u64| {
        cl_acc = cl_acc.wrapping_add(x * 2 + 1);
    };
    for &x in &v[..10] {
        bump(x);
    }

    let hrtb = hrtb_apply(id_byte, b"Concorde-Chip-Test");
    let rec = fib(18);

    let big: i128 = 1_000_000_000_000i128 * 987_654_321i128 + 42;
    let flt = ((1..=100).map(|i| (i as f64).sqrt()).sum::<f64>() * 1000.0) as u64;

    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let caught = catch_unwind(AssertUnwindSafe(panic_inner)).is_err();
    std::panic::set_hook(prev);
    let drops = DROPS.load(Ordering::SeqCst);
    assert!(caught && drops == 2);

    let mut handles = Vec::new();
    for tid in 1u64..=4 {
        handles.push(thread::spawn(move || {
            for _ in 0..25 {
                TLS_ACC.with(|c| c.set(c.get() + tid));
            }
            TLS_ACC.with(|c| c.get())
        }));
    }
    let mut tvals: Vec<u64> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    tvals.sort_unstable();
    v.push(tvals.iter().sum());

    let summary = format!(
        "m={mapped}|hm={hm_sum}|bm={bm_sum}|dyn={dyn_val}|cl={cl_acc}|hrtb={hrtb}|fib={rec}|big={big}|flt={flt}|drops={drops}|tls={tvals:?}|len={}",
        v.len()
    );
    let cksum = fnv1a(summary.as_bytes());
    println!("CHIP_TEST_OK:{cksum:016x}");
}
"#;

fn tripwire_path() -> PathBuf {
    let dir = std::env::var_os("TMPDIR").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("/tmp"));
    dir.join("concorde-gpu.tripped")
}

fn cmd_capture(prog: &str, args: &[&str]) -> String {
    match Command::new(prog).args(args).output() {
        Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout).trim().to_string(),
        Ok(o) => {
            let err = String::from_utf8_lossy(&o.stderr).trim().to_string();
            let out = String::from_utf8_lossy(&o.stdout).trim().to_string();
            if !out.is_empty() { out } else if !err.is_empty() { format!("<exit {}: {err}>", o.status) } else { format!("<exit {}>", o.status) }
        }
        Err(e) => format!("<unavailable: {e}>"),
    }
}

fn sysctl_val(key: &str) -> String {
    cmd_capture("/usr/sbin/sysctl", &["-n", key])
}

/// The target triple of the machine this diagnostic runs on (used for host-executing probes).
fn host_target() -> &'static str {
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("macos", "aarch64") => "aarch64-apple-darwin",
        ("macos", "x86_64") => "x86_64-apple-darwin",
        ("linux", "x86_64") => "x86_64-unknown-linux-gnu",
        ("linux", "aarch64") => "aarch64-unknown-linux-gnu",
        _ => "x86_64-unknown-linux-gnu",
    }
}

/// Human-readable CPU/host brand; Linux has no sysctl.
fn host_brand() -> String {
    #[cfg(target_os = "linux")]
    {
        if let Ok(s) = std::fs::read_to_string("/proc/cpuinfo") {
            for line in s.lines() {
                if let Some((k, v)) = line.split_once(':')
                    && k.trim() == "model name"
                    && !v.trim().is_empty()
                {
                    return v.trim().to_string();
                }
            }
        }
        return format!("unknown-{}", std::env::consts::ARCH);
    }
    #[cfg(target_os = "macos")]
    {
        sysctl_val("machdep.cpu.brand_string")
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        format!("unknown-{}", std::env::consts::ARCH)
    }
}

fn sanitize_chip_name(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_dash = true;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash {
            out.push('-');
            prev_dash = true;
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    if out.is_empty() { "unknown-chip".into() } else { out }
}

fn hex_of(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        let _ = write!(s, "{b:02x}");
    }
    s
}

fn decode_units(u: concorde_cpu::Units) -> String {
    let mut parts = Vec::new();
    for (flag, name) in [
        (concorde_cpu::Units::CPU, "cpu"),
        (concorde_cpu::Units::METAL_GPU, "gpu"),
        (concorde_cpu::Units::ARM_NEON, "neon"),
        (concorde_cpu::Units::ARM_CRC32, "crc"),
        (concorde_cpu::Units::ARM_AES, "aes"),
    ] {
        if u.has(flag) {
            parts.push(name);
        }
    }
    if parts.is_empty() { "none".into() } else { parts.join(",") }
}

fn rosetta_available() -> bool {
    Command::new("/usr/bin/arch").args(["-x86_64", "/usr/bin/true"]).output().is_ok_and(|o| o.status.success())
}

fn verify_elf_header(bytes: &[u8], want_machine: u16) -> Result<String, String> {
    if bytes.len() < 20 {
        return Err(format!("truncated ELF ({} bytes)", bytes.len()));
    }
    if &bytes[0..4] != b"\x7fELF" {
        return Err("missing ELF magic".into());
    }
    if bytes[4] != 2 || bytes[5] != 1 {
        return Err(format!("expected ELF64 LE, got class={} data={}", bytes[4], bytes[5]));
    }
    let e_type = u16::from_le_bytes([bytes[16], bytes[17]]);
    let e_machine = u16::from_le_bytes([bytes[18], bytes[19]]);
    if e_machine != want_machine {
        return Err(format!("expected e_machine={want_machine}, got {e_machine}"));
    }
    Ok(format!("ELF64 type={e_type} machine={e_machine}"))
}

fn verify_macho_header(bytes: &[u8], want_cpu: u32) -> Result<String, String> {
    if bytes.len() < 16 {
        return Err(format!("truncated Mach-O ({} bytes)", bytes.len()));
    }
    let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let cpu = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if magic != 0xFEED_FACF {
        return Err(format!("expected MH_MAGIC_64, got 0x{magic:08x}"));
    }
    if cpu != want_cpu {
        return Err(format!("expected cpu=0x{want_cpu:08x}, got 0x{cpu:08x}"));
    }
    Ok(format!("Mach-O 64 cpu=0x{cpu:08x}"))
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum ProbeKind {
    #[default]
    HostExec,
    CheckOnly,
    ElfArm64,
    ElfX86,
    DarwinX86,
}

struct ProbeSpec {
    name: &'static str,
    kind: ProbeKind,
    uses_gpu: bool,
    args: &'static [&'static str],
    env: &'static [(&'static str, &'static str)],
}

const PROBES: &[ProbeSpec] = &[
    ProbeSpec { name: "default-auto-cold", kind: ProbeKind::HostExec, uses_gpu: true, args: &["build", "--timings"], env: &[] },
    ProbeSpec { name: "default-auto-warm", kind: ProbeKind::HostExec, uses_gpu: true, args: &["build", "--timings"], env: &[] },
    ProbeSpec { name: "fast-mode", kind: ProbeKind::HostExec, uses_gpu: true, args: &["build", "--fast", "--timings"], env: &[] },
    ProbeSpec { name: "opt-O2", kind: ProbeKind::HostExec, uses_gpu: true, args: &["build", "-O2", "--timings"], env: &[] },
    ProbeSpec { name: "opt-Oz", kind: ProbeKind::HostExec, uses_gpu: true, args: &["build", "-Oz", "--timings"], env: &[] },
    ProbeSpec {
        name: "all-gpu-stages",
        kind: ProbeKind::HostExec,
        uses_gpu: true,
        args: &["build", "--units", "all", "--timings"],
        env: &[
            ("CONCORDE_LOAD_LEX", "gpu"),
            ("CONCORDE_BODY_PARSE", "gpu"),
            ("CONCORDE_LOWER_MERGE", "gpu"),
            ("CONCORDE_CG", "gpu"),
            ("CONCORDE_ALLOW_PARAVIRTUAL_GPU", "1"),
        ],
    },
    ProbeSpec {
        name: "gpu-lex-cpu-cg",
        kind: ProbeKind::HostExec,
        uses_gpu: true,
        args: &["build", "--units", "all", "--timings"],
        env: &[
            ("CONCORDE_LOAD_LEX", "gpu"),
            ("CONCORDE_BODY_PARSE", "gpu"),
            ("CONCORDE_CG", "cpu"),
            ("CONCORDE_ALLOW_PARAVIRTUAL_GPU", "1"),
        ],
    },
    ProbeSpec {
        name: "cpu-lex-gpu-cg",
        kind: ProbeKind::HostExec,
        uses_gpu: true,
        args: &["build", "--units", "all", "--timings"],
        env: &[
            ("CONCORDE_LOAD_LEX", "cpu"),
            ("CONCORDE_BODY_PARSE", "gpu"),
            ("CONCORDE_CG", "gpu"),
            ("CONCORDE_ALLOW_PARAVIRTUAL_GPU", "1"),
        ],
    },
    ProbeSpec {
        name: "cpu-simd-only",
        kind: ProbeKind::HostExec,
        uses_gpu: false,
        args: &["build", "--units", "no-gpu,neon,crc,aes", "--timings"],
        env: &[],
    },
    ProbeSpec {
        name: "cpu-scalar-only",
        kind: ProbeKind::HostExec,
        uses_gpu: false,
        args: &["build", "--units", "no-gpu,no-neon,no-crc,no-aes", "--timings"],
        env: &[],
    },
    ProbeSpec { name: "check-only", kind: ProbeKind::CheckOnly, uses_gpu: true, args: &["check", "--timings"], env: &[] },
    ProbeSpec {
        name: "cross-arm64-linux",
        kind: ProbeKind::ElfArm64,
        uses_gpu: true,
        args: &["build", "--target", "aarch64-unknown-linux-gnu", "--timings"],
        env: &[],
    },
    ProbeSpec {
        name: "cross-x86_64-darwin",
        kind: ProbeKind::DarwinX86,
        uses_gpu: true,
        args: &["build", "--target", "x86_64-apple-darwin", "--timings"],
        env: &[],
    },
    ProbeSpec {
        name: "cross-x86_64-linux",
        kind: ProbeKind::ElfX86,
        uses_gpu: true,
        args: &["build", "--target", "x86_64-unknown-linux-gnu", "--timings"],
        env: &[],
    },
];

#[derive(Default)]
struct ProbeOutcome {
    name: &'static str,
    kind: ProbeKind,
    cmd_line: String,
    env_desc: String,
    skipped: Option<String>,
    compile_status: String,
    compile_ok: bool,
    compile_ms: f64,
    out_bytes: u64,
    sha256: String,
    header_note: String,
    run_status: Option<String>,
    run_ok: bool,
    run_ms: Option<f64>,
    run_stdout: Option<String>,
    run_stderr: Option<String>,
    compile_stdout: String,
    compile_stderr: String,
    tripwire_tripped: bool,
    parity: String,
}

impl ProbeOutcome {
    fn run_col(&self) -> String {
        match (&self.run_status, self.run_ms) {
            (Some(st), Some(ms)) => format!("{st} ({ms:.1} ms)"),
            (Some(st), None) => st.clone(),
            (None, _) => self.compile_status.clone(),
        }
    }

    fn exec_cmd(&mut self, mut cmd: Command, prefix: &str) {
        let tr = Instant::now();
        match cmd.output() {
            Ok(ro) => {
                self.run_ms = Some(tr.elapsed().as_secs_f64() * 1e3);
                self.run_ok = ro.status.success();
                let st = format_exit_status(ro.status);
                self.run_status = Some(if prefix.is_empty() { st } else { format!("{prefix} {st}") });
                self.run_stdout = Some(String::from_utf8_lossy(&ro.stdout).into_owned());
                self.run_stderr = Some(String::from_utf8_lossy(&ro.stderr).into_owned());
            }
            Err(e) => {
                let tag = if prefix.is_empty() { "exec" } else { prefix };
                self.run_status = Some(format!("{tag} err: {e}"));
            }
        }
    }

    fn status_label(&self, extra_ok: bool) -> &'static str {
        if self.skipped.is_some() { "SKIP" }
        else if self.tripwire_tripped { "TRIP" }
        else if self.compile_ok && self.run_ok && extra_ok { "PASS" }
        else { "FAIL" }
    }
}

fn run_micro_section(report: &mut String, label: &str, f: impl FnOnce() -> Result<(String, bool), String>) -> bool {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(Ok((txt, ok))) => {
            report.push_str(&txt);
            ok
        }
        Ok(Err(e)) => {
            let _ = writeln!(report, "  [FAIL] {label} errored: {e}");
            false
        }
        Err(p) => {
            let _ = writeln!(report, "  [FAIL] {label} panicked: {}", crate::panic_message(&p));
            false
        }
    }
}

fn write_tripwire_dump(report: &mut String, trip_path: &Path) {
    let txt = std::fs::read_to_string(trip_path).unwrap_or_else(|e| format!("<read err: {e}>"));
    for line in txt.lines() {
        let _ = writeln!(report, "  | {line}");
    }
}

/// Pipe-safe stdout line writer (ignores `BrokenPipe` when piped to `head`, etc., so the report still gets saved).
macro_rules! outln {
    ($($t:tt)*) => {{
        use std::io::Write as _;
        let _ = writeln!(std::io::stdout(), $($t)*);
    }};
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MetalMicroStatus {
    Pass,
    Fail,
    Skipped,
}

impl MetalMicroStatus {
    fn label(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Fail => "FAIL",
            Self::Skipped => "SKIPPED",
        }
    }
    fn ok(self) -> bool {
        !matches!(self, Self::Fail)
    }
}

/// Runs Section 2's Metal GPU compute primitive sanity checks (4,096 elements each) against CPU reference.
fn run_metal_micro_checks(report: &mut String, devs: &[concorde_gpu::DeviceDiagnostics], tripwire_before: bool) -> MetalMicroStatus {
    let _ = writeln!(report, "Detected Metal devices: {}", devs.len());
    for (i, d) in devs.iter().enumerate() {
        let _ = writeln!(report, "  Device[{i}]: {}", d.name);
        let _ = writeln!(
            report,
            "    unified={} low_power={} removable={} headless={} paravirtual={}",
            d.has_unified_memory, d.is_low_power, d.is_removable, d.is_headless, d.is_paravirtual
        );
        let _ = writeln!(
            report,
            "    working_set={} MiB, max_buffer={} MiB, max_tg_mem={} B, max_tg_threads={:?}",
            d.recommended_max_working_set_bytes >> 20,
            d.max_buffer_bytes >> 20,
            d.max_threadgroup_memory_bytes,
            d.max_threads_per_threadgroup
        );
        let _ = writeln!(report, "    families: {:?}", d.families);
    }
    if devs.is_empty() && cfg!(target_vendor = "apple") {
        let _ = writeln!(report, "  (no Metal device present; skipping GPU primitive micro-checks)");
        return MetalMicroStatus::Skipped;
    }
    if devs.is_empty() {
        let _ = writeln!(report, "  (no Metal devices; probing the WebGPU backend through MetalContext)");
    }
    if tripwire_before {
        let _ = writeln!(report, "  (GPU tripwire already set before run; skipping GPU primitive micro-checks)");
        return MetalMicroStatus::Fail;
    }
    if run_micro_section(report, "Metal GPU micro-checks", || {
        let mut s = String::new();
        let mut all_ok = true;
        let mut ctx = concorde_gpu::MetalContext::empty()?;
        let st = ctx.startup();
        let _ = writeln!(
            s,
            "MetalContext::empty(): has_device={} device_ms={:.2} queue_ms={:.2} boot={}",
            ctx.has_device(),
            st.device_ms,
            st.queue_ms,
            st.boot
        );
        if !ctx.has_device() {
            let _ = writeln!(s, "  (context fell back to host-only; skipping GPU compute checks)");
            return Ok((s, true));
        }
        concorde_gpu::register_all(&mut ctx)?;
        const N: usize = 4096;
        let mut record = |ok: bool, desc: std::fmt::Arguments<'_>, ms: f64| {
            all_ok &= ok;
            let _ = writeln!(s, "  [{}] {desc}: {ms:.2} ms", if ok { "PASS" } else { "FAIL" });
        };

        // 1. fill_u32
        let fill_buf = ctx.alloc_buffer::<u32>(N)?;
        let b = ctx.begin_batch()?;
        concorde_gpu::ops::encode_fill_u32(&ctx, &b, &fill_buf, N, 0xA55A_1234)?;
        let ms_fill = b.commit_and_wait()?;
        record(fill_buf.as_slice().iter().all(|&v| v == 0xA55A_1234), format_args!("gpu fill_u32 ({N} elems)"), ms_fill);

        // 2. scan_u32 (exclusive prefix sum + total)
        let scan_in_cpu: Vec<u32> = (0..N as u32).map(|i| (i % 7) + 1).collect();
        let mut scan_ref = Vec::with_capacity(N);
        let mut acc = 0u32;
        for &v in &scan_in_cpu {
            scan_ref.push(acc);
            acc = acc.wrapping_add(v);
        }
        let scan_in = ctx.upload_slice(&scan_in_cpu)?;
        let scan_out = ctx.alloc_zeroed::<u32>(N)?;
        let scan_tot = ctx.alloc_zeroed::<u32>(1)?;
        let b = ctx.begin_batch()?;
        concorde_gpu::scan::encode_scan_u32_total(&ctx, &b, &scan_in, &scan_out, &scan_tot, N)?;
        let ms_scan = b.commit_and_wait()?;
        let tot = scan_tot.as_slice()[0];
        record(scan_out.as_slice() == scan_ref.as_slice() && tot == acc, format_args!("gpu scan_u32 ({N} elems, total={tot})"), ms_scan);

        // 3. reduce_sum_u32
        let red_in_cpu: Vec<u32> = (0..N as u32).map(|i| (i % 13) + 1).collect();
        let red_ref: u32 = red_in_cpu.iter().copied().fold(0u32, u32::wrapping_add);
        let red_in = ctx.upload_slice(&red_in_cpu)?;
        let red_out = ctx.alloc_zeroed::<u32>(1)?;
        let b = ctx.begin_batch()?;
        concorde_gpu::reduce::encode_reduce_u32(&ctx, &b, concorde_gpu::reduce::ReduceOp::Sum, &red_in, &red_out, N)?;
        let ms_red = b.commit_and_wait()?;
        let sum = red_out.as_slice()[0];
        record(sum == red_ref, format_args!("gpu reduce_sum_u32 ({N} elems, sum={sum})"), ms_red);

        // 4. compact_u32
        let cmp_flags_cpu: Vec<u32> = (0..N as u32).map(|i| u32::from(i % 3 == 0 || i % 5 == 0)).collect();
        let cmp_src_cpu: Vec<u32> = (0..N as u32).map(|i| i * 17 + 3).collect();
        let cmp_ref: Vec<u32> = cmp_src_cpu.iter().zip(&cmp_flags_cpu).filter(|&(_, &f)| f != 0).map(|(&x, _)| x).collect();
        let cmp_flags = ctx.upload_slice(&cmp_flags_cpu)?;
        let cmp_src = ctx.upload_slice(&cmp_src_cpu)?;
        let cmp_dst = ctx.alloc_zeroed::<u32>(N)?;
        let cmp_cnt = ctx.alloc_zeroed::<u32>(1)?;
        let b = ctx.begin_batch()?;
        concorde_gpu::compact::encode_select_u32(&ctx, &b, &cmp_flags, &cmp_src, &cmp_dst, &cmp_cnt, N)?;
        let ms_cmp = b.commit_and_wait()?;
        let got_cnt = cmp_cnt.as_slice()[0] as usize;
        record(got_cnt == cmp_ref.len() && &cmp_dst.as_slice()[..got_cnt] == cmp_ref.as_slice(), format_args!("gpu compact_u32 ({N} elems -> {got_cnt} kept)"), ms_cmp);

        // 5. radix_sort_u32 (stability + ascending order check)
        let keys_cpu: Vec<u32> = (0..N as u32).map(|i| (i.wrapping_mul(2654435761) ^ (i >> 3)) & 0x3FFF).collect();
        let vals_cpu: Vec<u32> = (0..N as u32).collect();
        let mut pairs_ref: Vec<(u32, u32)> = keys_cpu.iter().copied().zip(vals_cpu.iter().copied()).collect();
        pairs_ref.sort_by_key(|&(k, _)| k); // stable sort
        let keys_buf = ctx.upload_slice(&keys_cpu)?;
        let vals_buf = ctx.upload_slice(&vals_cpu)?;
        let b = ctx.begin_batch()?;
        concorde_gpu::radix::encode_radix_sort_u32(&ctx, &b, &keys_buf, &vals_buf, N, 16)?;
        let ms_rad = b.commit_and_wait()?;
        let ok_rad = keys_buf.as_slice().iter().copied().zip(vals_buf.as_slice().iter().copied()).eq(pairs_ref.iter().copied());
        record(ok_rad, format_args!("gpu radix_sort_u32 ({N} pairs, stable 16-bit)"), ms_rad);

        let _ = writeln!(s, "\nMetal shader library build report:\n{}", ctx.report());
        drop(ctx);
        concorde_gpu::release_lock_when_idle();
        Ok((s, all_ok))
    }) {
        MetalMicroStatus::Pass
    } else {
        MetalMicroStatus::Fail
    }
}

/// Runs Section 2's CPU SIMD vs scalar micro-parity checks (`CpuLexer` + `concorde_cpu::digest::aes128`).
fn run_cpu_simd_micro_checks(report: &mut String, stress_src_path: &Path) -> bool {
    run_micro_section(report, "CPU SIMD micro-checks", || {
        let mut s = String::new();
        let orig = concorde_cpu::Capabilities::discover();
        let scalar = concorde_cpu::Capabilities::from_spec("no-gpu,no-neon,no-crc,no-aes");

        // 1. CpuLexer SIMD/CRC vs scalar parity.
        let lex_timed = |caps| -> Result<(_, f64), String> {
            concorde_cpu::Capabilities::set_global(caps);
            let t = Instant::now();
            Ok((concorde_lex::cpu::CpuLexer::new(1).lex_paths(&[stress_src_path])?, t.elapsed().as_secs_f64() * 1e3))
        };
        let (lex_fast, ms_fast) = lex_timed(orig)?;
        let (lex_scalar, ms_scalar) = lex_timed(scalar)?;
        let ok_lex = lex_fast.lex.token_count() == lex_scalar.lex.token_count()
            && lex_fast.lex.symbol_count() == lex_scalar.lex.symbol_count()
            && lex_fast.lex.kind() == lex_scalar.lex.kind()
            && lex_fast.lex.flags() == lex_scalar.lex.flags()
            && lex_fast.lex.lo() == lex_scalar.lex.lo()
            && lex_fast.lex.hi() == lex_scalar.lex.hi()
            && lex_fast.lex.aux() == lex_scalar.lex.aux();
        let _ = writeln!(
            s,
            "  [{}] cpu_lex SIMD ({}) vs scalar parity: {} tokens, {} symbols ({ms_fast:.2} ms vs {ms_scalar:.2} ms)",
            if ok_lex { "PASS" } else { "FAIL" },
            decode_units(orig.units),
            lex_fast.lex.token_count(),
            lex_fast.lex.symbol_count(),
        );

        // 2. Digest determinism & 1-bit sensitivity under both discovered (AES) and scalar modes.
        let mut payload: Vec<u8> = (0..8192u32).map(|i| (i.wrapping_mul(37) % 251) as u8).collect();
        let mut check_digest = |caps| {
            concorde_cpu::Capabilities::set_global(caps);
            let a = concorde_cpu::digest::aes128(&payload);
            let b = concorde_cpu::digest::aes128(&payload);
            payload[4095] ^= 1;
            let flip = concorde_cpu::digest::aes128(&payload);
            payload[4095] ^= 1;
            (a == b && a != flip, a)
        };
        let (ok_hw, d_hw_a) = check_digest(orig);
        let (ok_sc, d_sc_a) = check_digest(scalar);
        concorde_cpu::Capabilities::set_global(orig);
        let _ = writeln!(
            s,
            "  [{}] cpu digest determinism & sensitivity: hw_aes={ok_hw} ({d_hw_a:032x}) scalar={ok_sc} ({d_sc_a:032x})",
            if ok_hw && ok_sc { "PASS" } else { "FAIL" },
        );
        Ok((s, ok_lex && ok_hw && ok_sc))
    })
}

fn format_exit_status(st: std::process::ExitStatus) -> String {
    if let Some(code) = st.code() {
        return format!("exit {code}");
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(sig) = st.signal() {
            return format!("signal {sig}");
        }
    }
    format!("{st}")
}

/// Entry point for `concorde --chip-test ...` / `concorde chip-test ...`.
pub fn run(args: &[String]) -> ! {
    #[cfg(unix)]
    // Ignore SIGPIPE so piping `concorde --chip-test | head` never terminates before the report is written.
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_IGN);
    }
    let parsed = match parse_args(args) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("concorde: {e}");
            std::process::exit(2);
        }
    };
    let unix_ts = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let brand = host_brand();
    let chip_slug = sanitize_chip_name(&brand);
    let report_path = parsed
        .out
        .unwrap_or_else(|| PathBuf::from(format!("concorde-chip-report-{chip_slug}-{unix_ts}.txt")));

    let exe = std::env::current_exe().unwrap_or_else(|e| {
        eprintln!("concorde: error: cannot locate current executable: {e}");
        std::process::exit(1);
    });
    let work_dir = std::env::temp_dir().join(format!("concorde-chip-test-{}", std::process::id()));
    if let Err(e) = std::fs::create_dir_all(&work_dir) {
        eprintln!("concorde: error: cannot create {}: {e}", work_dir.display());
        std::process::exit(1);
    }

    let (src_path, using_builtin) = match &parsed.file {
        Some(f) => (f.clone(), false),
        None => {
            let p = work_dir.join("chip_stress.rs");
            if let Err(e) = std::fs::write(&p, STRESS_PROGRAM) {
                eprintln!("concorde: error: cannot write stress program: {e}");
                let _ = std::fs::remove_dir_all(&work_dir);
                std::process::exit(1);
            }
            (p, true)
        }
    };

    let mut report = String::with_capacity(64 << 10);
    let _ = writeln!(report, "================================================================================");
    let _ = writeln!(report, "CONCORDE CHIP & FASTPATH DIAGNOSTIC REPORT");
    let _ = writeln!(report, "================================================================================\n");

    // -------------------------------------------------------------------------
    // Section 1 — System, CPU, Memory, OS, Toolchain & Environment
    // -------------------------------------------------------------------------
    let _ = writeln!(report, "## SECTION 1: SYSTEM, CPU, MEMORY, OS, TOOLCHAIN & ENVIRONMENT\n");
    let utc_str = cmd_capture("/bin/date", &["-u", "+%Y-%m-%dT%H:%M:%SZ"]);
    let _ = writeln!(report, "Timestamp UTC:    {utc_str} (unix={unix_ts})");
    let _ = writeln!(report, "Concorde binary:  {}", exe.display());
    let _ = writeln!(report, "Concorde version: {}", env!("CARGO_PKG_VERSION"));
    let _ = writeln!(report, "Host arch/OS:     {}-{}", std::env::consts::ARCH, std::env::consts::OS);
    let _ = writeln!(report, "uname -a:         {}", cmd_capture("/usr/bin/uname", &["-a"]));
    if cfg!(target_os = "macos") {
        let sw_vers = cmd_capture("/usr/bin/sw_vers", &[]);
        let _ = writeln!(report, "sw_vers:\n{}", sw_vers.lines().map(|l| format!("  {l}")).collect::<Vec<_>>().join("\n"));

        let _ = writeln!(report, "\nHardware sysctl:");
        for key in [
            "machdep.cpu.brand_string",
            "hw.model",
            "hw.machine",
            "hw.ncpu",
            "hw.physicalcpu",
            "hw.logicalcpu",
            "hw.perflevel0.physicalcpu",
            "hw.perflevel1.physicalcpu",
            "hw.perflevel2.physicalcpu",
            "hw.memsize",
            "hw.pagesize",
            "hw.cachelinesize",
            "hw.l1icachesize",
            "hw.l1dcachesize",
            "hw.l2cachesize",
            "hw.perflevel0.l2cachesize",
            "hw.perflevel1.l2cachesize",
            "hw.perflevel2.l2cachesize",
        ] {
            let _ = writeln!(report, "  {key} = {}", sysctl_val(key));
        }
        let arm_opt = cmd_capture("/usr/sbin/sysctl", &["hw.optional.arm"]);
        let _ = writeln!(report, "\nhw.optional.arm:");
        for line in arm_opt.lines() {
            let _ = writeln!(report, "  {line}");
        }
    } else {
        let _ = writeln!(report, "sw_vers: n/a (not macOS)");
        let _ = writeln!(report, "\nHost details:");
        let _ = writeln!(report, "  cpu brand: {}", host_brand());
        let _ = writeln!(report, "  logical cpus: {}", std::thread::available_parallelism().map_or(0, |n| n.get()));
        let _ = writeln!(report, "  host target: {}", host_target());
    }

    let metal_devs = concorde_gpu::all_device_diagnostics();
    let mut caps = concorde_cpu::Capabilities::discover();
    if metal_devs.is_empty() {
        caps.units.0 &= !concorde_cpu::Units::METAL_GPU.0;
    }
    let _ = writeln!(report, "\nConcorde auto-discovered capabilities:");
    let _ = writeln!(report, "  units bitmask:     0x{:08x} ({})", caps.units.0, decode_units(caps.units));
    let _ = writeln!(report, "  cpu_threads:       {}", caps.cpu_threads);
    let _ = writeln!(
        report,
        "  host_memory_bytes: {} ({:.2} GiB, is_low_memory={})",
        concorde_cpu::host_memory_bytes(),
        concorde_cpu::host_memory_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        concorde_cpu::is_low_memory()
    );

    let mut env_vars: Vec<(String, String)> = std::env::vars()
        .filter(|(k, _)| k.starts_with("CONCORDE_") || k.starts_with("MTL_"))
        .collect();
    env_vars.sort();
    let _ = writeln!(report, "\nCONCORDE_* / MTL_* environment variables ({}):", env_vars.len());
    if env_vars.is_empty() {
        let _ = writeln!(report, "  (none)");
    } else {
        for (k, v) in &env_vars {
            let _ = writeln!(report, "  {k}={v}");
        }
    }

    let trip_path = tripwire_path();
    let tripwire_before = trip_path.exists();
    let _ = writeln!(report, "\nGPU tripwire ({}): exists={tripwire_before}", trip_path.display());
    if tripwire_before {
        write_tripwire_dump(&mut report, &trip_path);
    }

    let sysroot_str = match crate::sysroot::resolve(None) {
        Ok(p) => p.display().to_string(),
        Err(e) => format!("<ERROR: {e}>"),
    };
    let has_rosetta = rosetta_available();
    let _ = writeln!(report, "\nToolchain:");
    let _ = writeln!(report, "  resolved sysroot:  {sysroot_str}");
    let _ = writeln!(report, "  Rosetta 2 x86_64:  {has_rosetta}");
    let rustc_v = cmd_capture("rustc", &["--version", "--verbose"]);
    let _ = writeln!(report, "  rustc -vV:\n{}", rustc_v.lines().map(|l| format!("    {l}")).collect::<Vec<_>>().join("\n"));

    // -------------------------------------------------------------------------
    // Section 2 — Metal GPU Deep Probe & Micro-Fastpath Parity
    // -------------------------------------------------------------------------
    outln!("Concorde --chip-test on {brand} (units={}, threads={})", decode_units(caps.units), caps.cpu_threads);
    outln!("  input: {} | report: {}", src_path.display(), report_path.display());
    outln!("[1/2] Running Metal GPU & CPU SIMD micro-checks...");

    let _ = writeln!(report, "\n================================================================================");
    let _ = writeln!(report, "## SECTION 2: METAL GPU DEEP PROBE & MICRO-FASTPATH PARITY\n");
    let gpu_micro = run_metal_micro_checks(&mut report, &metal_devs, tripwire_before);
    let _ = writeln!(report, "\nCPU SIMD vs scalar micro-parity:");
    let cpu_micro_ok = run_cpu_simd_micro_checks(&mut report, &src_path);
    outln!(
        "  micro-checks: metal_gpu={} cpu_simd={}",
        gpu_micro.label(),
        if cpu_micro_ok { "PASS" } else { "FAIL" }
    );

    // -------------------------------------------------------------------------
    // Section 3 — Exhaustive Fastpath Matrix
    // -------------------------------------------------------------------------
    outln!(
        "\n[2/2] Running fastpath matrix ({} probes)...",
        PROBES.iter().filter(|p| !parsed.no_cross || matches!(p.kind, ProbeKind::HostExec | ProbeKind::CheckOnly)).count()
    );
    outln!(
        "  {:<20} | {:<7} | {:>9} | {:>10} | {:<18} | {}",
        "probe", "status", "compile", "size", "sha256 / header", "run / parity"
    );
    outln!("  {:-<20}-+-{:-<7}-+-{:-<9}-+-{:-<10}-+-{:-<18}-+-{:-<26}", "", "", "", "", "", "");

    let mut outcomes: Vec<ProbeOutcome> = Vec::with_capacity(PROBES.len());
    let mut tripwire_now = trip_path.exists();

    for (idx, probe) in PROBES.iter().enumerate() {
        if parsed.no_cross && !matches!(probe.kind, ProbeKind::HostExec | ProbeKind::CheckOnly) {
            continue;
        }
        let out_bin = work_dir.join(format!("p{idx:02}_{}", probe.name));
        let mut cmd_args: Vec<String> = Vec::new();
        // `probe.args[0]` is `"build"` or `"check"`, followed by `<src>`, optional `-o <out>`, then extra flags.
        cmd_args.push(probe.args[0].to_string());
        cmd_args.push(src_path.to_string_lossy().into_owned());
        if probe.kind != ProbeKind::CheckOnly {
            cmd_args.push("-o".into());
            cmd_args.push(out_bin.to_string_lossy().into_owned());
        }
        for &a in &probe.args[1..] {
            cmd_args.push(a.to_string());
        }
        if matches!(probe.kind, ProbeKind::HostExec) && !cmd_args.iter().any(|a| a == "--target") {
            cmd_args.push("--target".into());
            cmd_args.push(host_target().into());
        }
        let cmd_line = format!("{} {}", exe.display(), cmd_args.join(" "));
        let env_desc = if probe.env.is_empty() {
            "(default)".to_string()
        } else {
            probe.env.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(" ")
        };

        if tripwire_now && probe.uses_gpu {
            let o = ProbeOutcome {
                name: probe.name,
                kind: probe.kind,
                cmd_line,
                env_desc,
                skipped: Some("GPU tripwire set".into()),
                compile_status: "SKIP".into(),
                sha256: "-".into(),
                header_note: "skipped (tripwire)".into(),
                parity: "SKIP".into(),
                ..Default::default()
            };
            outln!("  {:<20} | {:<7} | {:>9} | {:>10} | {:<18} | {}", o.name, "SKIP", "-", "-", "-", "GPU tripwire set");
            outcomes.push(o);
            continue;
        }

        let make_cmd = |with_bt: bool| {
            let mut cmd = Command::new(&exe);
            cmd.args(&cmd_args);
            for k in [
                "CONCORDE_UNITS",
                "CONCORDE_LOAD_LEX",
                "CONCORDE_BODY_PARSE",
                "CONCORDE_LOWER_MERGE",
                "CONCORDE_CG",
                "CONCORDE_ALLOW_PARAVIRTUAL_GPU",
                "CONCORDE_STRIP_SYMS",
                "CONCORDE_PANICS",
            ] {
                cmd.env_remove(k);
            }
            if with_bt {
                cmd.env("CONCORDE_PANICS", "bt");
            }
            for &(k, v) in probe.env {
                cmd.env(k, v);
            }
            cmd
        };

        let t0 = Instant::now();
        let out_res = make_cmd(false).output();
        let compile_ms = t0.elapsed().as_secs_f64() * 1e3;

        let tripped_after = !tripwire_now && trip_path.exists();
        if tripped_after {
            tripwire_now = true;
        }

        let (compile_ok, compile_status, compile_stdout, mut compile_stderr) = match out_res {
            Ok(o) => (
                o.status.success(),
                format_exit_status(o.status),
                String::from_utf8_lossy(&o.stdout).into_owned(),
                String::from_utf8_lossy(&o.stderr).into_owned(),
            ),
            Err(e) => (false, format!("spawn err: {e}"), String::new(), String::new()),
        };

        // Only capture `CONCORDE_PANICS=bt` on actual failures (avoids capturing backtraces for benign `with_far_retry`
        // catches inside `std` on passing builds, keeping timings authentic and the report concise).
        if !compile_ok && !tripwire_now
            && let Ok(bt_out) = make_cmd(true).output()
        {
            let bt_err = String::from_utf8_lossy(&bt_out.stderr);
            if !bt_err.trim().is_empty() {
                let _ = write!(compile_stderr, "\n--- failure retry stderr (CONCORDE_PANICS=bt) ---\n{}", bt_err.trim_end());
            }
            if !tripwire_now && trip_path.exists() {
                tripwire_now = true;
            }
        }

        let mut o = ProbeOutcome {
            name: probe.name,
            kind: probe.kind,
            cmd_line,
            env_desc,
            compile_status,
            compile_ok,
            compile_ms,
            sha256: "-".into(),
            compile_stdout,
            compile_stderr,
            tripwire_tripped: tripped_after,
            ..Default::default()
        };

        if o.compile_ok && probe.kind != ProbeKind::CheckOnly {
            match std::fs::read(&out_bin) {
                Ok(bytes) => {
                    o.out_bytes = bytes.len() as u64;
                    o.sha256 = hex_of(&concorde_codegen::cpu::sha256(&bytes));
                    match probe.kind {
                        ProbeKind::HostExec => {
                            if cfg!(target_os = "linux") {
                                let mach = if cfg!(target_arch = "aarch64") { 183 } else { 62 };
                                match verify_elf_header(&bytes, mach) {
                                    Ok(h) => {
                                        o.header_note = h;
                                        o.exec_cmd(Command::new(&out_bin), "");
                                    }
                                    Err(e) => {
                                        o.header_note = format!("ERR: {e}");
                                        o.run_status = Some(format!("ELF ERR: {e}"));
                                    }
                                }
                            } else {
                                o.header_note = verify_macho_header(&bytes, 0x0100_000C).unwrap_or_else(|e| format!("ERR: {e}"));
                                o.exec_cmd(Command::new(&out_bin), "");
                            }
                        }
                        ProbeKind::DarwinX86 => {
                            o.header_note = verify_macho_header(&bytes, 0x0100_0007).unwrap_or_else(|e| format!("ERR: {e}"));
                            if has_rosetta {
                                let mut cmd = Command::new("/usr/bin/arch");
                                cmd.arg("-x86_64").arg(&out_bin);
                                o.exec_cmd(cmd, "rosetta");
                            } else {
                                o.run_ok = !o.header_note.starts_with("ERR:");
                                o.run_status = Some("no rosetta (header OK)".into());
                            }
                        }
                        ProbeKind::ElfArm64 | ProbeKind::ElfX86 => {
                            let (mach, label) = if probe.kind == ProbeKind::ElfArm64 { (183, "AArch64") } else { (62, "x86_64") };
                            match verify_elf_header(&bytes, mach) {
                                Ok(h) => {
                                    o.header_note = h;
                                    o.run_ok = true;
                                    o.run_status = Some(format!("ELF64 {label} OK"));
                                }
                                Err(e) => {
                                    o.header_note = format!("ERR: {e}");
                                    o.run_status = Some(format!("ELF ERR: {e}"));
                                }
                            }
                        }
                        ProbeKind::CheckOnly => {}
                    }
                }
                Err(e) => o.header_note = format!("read err: {e}"),
            }
            let _ = std::fs::remove_file(&out_bin);
        } else if o.compile_ok && probe.kind == ProbeKind::CheckOnly {
            o.header_note = "metadata/check".into();
            o.run_ok = true;
            o.run_status = Some("check OK".into());
        }

        // On runtime failure or any back-end rejection/stub, capture the exact `CONCORDE_FAIL_LIST` symbols & reasons
        // into Section 4 (zero overhead on clean passing probes).
        let needs_fail_list = !tripwire_now
            && ((!o.run_ok && o.compile_ok)
                || o.compile_stderr.contains("rejected by the back end")
                || o.compile_stderr.contains("failed to compile and abort"));
        if needs_fail_list {
            let fl_path = work_dir.join(format!("fail_list_{:02}_{}.tsv", idx + 1, probe.name));
            let _ = std::fs::remove_file(&fl_path);
            let mut diag_cmd = make_cmd(false);
            diag_cmd.env("CONCORDE_FAIL_LIST", &fl_path);
            let _ = diag_cmd.output();
            if let Ok(tsv) = std::fs::read_to_string(&fl_path) {
                let lines: Vec<&str> = tsv.lines().take(60).collect();
                if !lines.is_empty() {
                    let _ = writeln!(o.compile_stderr, "\n--- CONCORDE_FAIL_LIST (first {} lines) ---", lines.len());
                    for l in lines {
                        let _ = writeln!(o.compile_stderr, "{l}");
                    }
                }
            }
            let _ = std::fs::remove_file(&fl_path);
            let _ = std::fs::remove_file(&out_bin);
            if !tripwire_now && trip_path.exists() {
                tripwire_now = true;
            }
        }

        let builtin_ok = !using_builtin
            || o.run_stdout.as_deref().is_none_or(|s| s.lines().any(|l| l.starts_with("CHIP_TEST_OK:")));
        let status_label = o.status_label(builtin_ok);
        let short_id = if o.sha256.len() >= 16 { &o.sha256[..16] } else { &o.header_note };
        outln!(
            "  {:<20} | {:<7} | {:>6.1} ms | {:>10} | {:<18} | {}",
            probe.name, status_label, o.compile_ms, o.out_bytes, short_id, o.run_col()
        );
        outcomes.push(o);
    }

    // Finalize parity against `cpu-scalar-only` reference stdout.
    let ref_stdout = outcomes
        .iter()
        .find(|o| o.name == "cpu-scalar-only" && o.compile_ok && o.run_ok)
        .and_then(|o| o.run_stdout.clone());

    let mut total_pass = 0usize;
    let mut total_fail = 0usize;
    let mut total_skip = 0usize;
    for o in &mut outcomes {
        if o.skipped.is_some() {
            total_skip += 1;
            continue;
        }
        let parity_ok = match (&o.run_stdout, &ref_stdout) {
            (Some(got), Some(want)) => {
                if got == want {
                    o.parity = "EXACT MATCH vs cpu-scalar-only".into();
                    true
                } else {
                    o.parity = format!(
                        "MISMATCH vs cpu-scalar-only (got {:?}, want {:?})",
                        got.trim(),
                        want.trim()
                    );
                    false
                }
            }
            (Some(got), None) => {
                let ok = !using_builtin || got.lines().any(|l| l.starts_with("CHIP_TEST_OK:"));
                o.parity = if ok { "OK (no scalar ref)".into() } else { "MISSING CHIP_TEST_OK".into() };
                ok
            }
            (None, _) => {
                o.parity = match o.kind {
                    ProbeKind::CheckOnly => "n/a (check-only)".into(),
                    ProbeKind::ElfArm64 | ProbeKind::ElfX86 => o.header_note.clone(),
                    ProbeKind::DarwinX86 => o.run_status.clone().unwrap_or_else(|| o.header_note.clone()),
                    ProbeKind::HostExec => "not executed".into(),
                };
                true
            }
        };
        if o.compile_ok && o.run_ok && parity_ok && !o.tripwire_tripped {
            total_pass += 1;
        } else {
            total_fail += 1;
        }
    }

    // Write Section 3 summary table into report.
    let _ = writeln!(report, "\n================================================================================");
    let _ = writeln!(report, "## SECTION 3: EXHAUSTIVE FASTPATH MATRIX SUMMARY\n");
    let _ = writeln!(
        report,
        "Input program: {} ({})\nReference stdout (`cpu-scalar-only`): {}\n",
        src_path.display(),
        if using_builtin { "built-in stress program" } else { "user file" },
        ref_stdout.as_deref().map_or("<none>".to_string(), |s| format!("{:?}", s.trim()))
    );
    let _ = writeln!(
        report,
        "{:<20} | {:<7} | {:>9} | {:>10} | {:<16} | {:<22} | {}",
        "probe", "result", "compile", "bytes", "sha256[..16]", "run", "parity / header"
    );
    let _ = writeln!(
        report,
        "{:-<20}-+-{:-<7}-+-{:-<9}-+-{:-<10}-+-{:-<16}-+-{:-<22}-+-{:-<30}",
        "", "", "", "", "", "", ""
    );
    for o in &outcomes {
        let res_str = o.status_label(!o.parity.starts_with("MISMATCH") && !o.parity.starts_with("MISSING"));
        let short_sha = if o.sha256.len() >= 16 { &o.sha256[..16] } else { &o.sha256 };
        let _ = writeln!(
            report,
            "{:<20} | {:<7} | {:>6.1} ms | {:>10} | {:<16} | {:<22} | {}",
            o.name, res_str, o.compile_ms, o.out_bytes, short_sha, o.run_col(), o.parity
        );
    }
    let _ = writeln!(
        report,
        "\nTotals: {total_pass} passed, {total_fail} failed, {total_skip} skipped (gpu_micro={}, cpu_micro={cpu_micro_ok})",
        gpu_micro.label()
    );

    if trip_path.exists() {
        let _ = writeln!(report, "\nGPU tripwire after matrix ({}): PRESENT", trip_path.display());
        write_tripwire_dump(&mut report, &trip_path);
    } else {
        let _ = writeln!(report, "\nGPU tripwire after matrix ({}): CLEAN", trip_path.display());
    }

    // -------------------------------------------------------------------------
    // Section 4 — Detailed Per-Probe Logs
    // -------------------------------------------------------------------------
    let _ = writeln!(report, "\n================================================================================");
    let _ = writeln!(report, "## SECTION 4: DETAILED PER-PROBE LOGS\n");
    for (i, o) in outcomes.iter().enumerate() {
        let _ = writeln!(report, "--------------------------------------------------------------------------------");
        let _ = writeln!(report, "### Probe {:02}: {}", i + 1, o.name);
        let _ = writeln!(report, "Command:       {}", o.cmd_line);
        let _ = writeln!(report, "Env:           {}", o.env_desc);
        if let Some(why) = &o.skipped {
            let _ = writeln!(report, "Skipped:       {why}\n");
            continue;
        }
        let _ = writeln!(report, "Compile:       {} ({:.2} ms)", o.compile_status, o.compile_ms);
        let _ = writeln!(report, "Output bytes:  {}", o.out_bytes);
        let _ = writeln!(report, "SHA-256:       {}", o.sha256);
        let _ = writeln!(report, "Header check:  {}", o.header_note);
        if let Some(rs) = &o.run_status {
            let ms_s = o.run_ms.map_or(String::new(), |m| format!(" ({m:.2} ms)"));
            let _ = writeln!(report, "Run:           {rs}{ms_s}");
        }
        let _ = writeln!(report, "Parity:        {}", o.parity);
        if o.tripwire_tripped {
            let _ = writeln!(report, "TRIPWIRE:      NEWLY TRIPPED BY THIS PROBE!");
        }
        for (label, text) in [
            ("run stdout", o.run_stdout.as_deref().unwrap_or("")),
            ("run stderr", o.run_stderr.as_deref().unwrap_or("")),
            ("compile stdout (--timings)", o.compile_stdout.as_str()),
            ("compile stderr", o.compile_stderr.as_str()),
        ] {
            if !text.is_empty() {
                let _ = writeln!(report, "--- {label} ---\n{}", text.trim_end());
            }
        }
        let _ = writeln!(report);
    }

    let _ = std::fs::remove_dir_all(&work_dir);

    if let Some(parent) = report_path.parent()
        && !parent.as_os_str().is_empty()
    {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Err(e) = std::fs::write(&report_path, &report) {
        eprintln!("concorde: error: failed to write chip report to {}: {e}", report_path.display());
        std::process::exit(1);
    }

    let all_green = gpu_micro.ok() && cpu_micro_ok && total_fail == 0 && total_skip == 0 && !trip_path.exists();
    outln!(
        "\nSummary: {total_pass} passed, {total_fail} failed, {total_skip} skipped | tripwire={}",
        if trip_path.exists() { "TRIPPED" } else { "CLEAN" }
    );
    outln!("Report saved to: {}", report_path.display());
    std::process::exit(if all_green { 0 } else { 1 });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(s: &[&str]) -> Vec<String> {
        s.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn parses_chip_test_flags_and_variants() {
        assert!(is_requested(&v(&["concorde", "--chip-test"])));
        assert!(is_requested(&v(&["concorde", "--chip-test=out.txt"])));
        assert!(is_requested(&v(&["concorde", "chip-test"])));
        assert!(!is_requested(&v(&["concorde", "build", "a.rs"])));
        assert!(!is_requested(&v(&["concorde"])));

        assert_eq!(parse_args(&v(&["concorde", "--chip-test"])).unwrap(), ChipTestArgs::default());
        assert_eq!(
            parse_args(&v(&["concorde", "--chip-test=rep.txt", "prog.rs", "--no-cross"])).unwrap(),
            ChipTestArgs { file: Some(PathBuf::from("prog.rs")), out: Some(PathBuf::from("rep.txt")), no_cross: true }
        );
        assert_eq!(
            parse_args(&v(&["concorde", "chip-test", "-o", "/tmp/r.txt", "foo.rs"])).unwrap(),
            ChipTestArgs { file: Some(PathBuf::from("foo.rs")), out: Some(PathBuf::from("/tmp/r.txt")), no_cross: false }
        );
        assert_eq!(
            parse_args(&v(&["concorde", "--chip-test", "--out=/tmp/r2.txt"])).unwrap(),
            ChipTestArgs { file: None, out: Some(PathBuf::from("/tmp/r2.txt")), no_cross: false }
        );
        assert_eq!(
            parse_args(&v(&["concorde", "--chip-test", "--out", "/tmp/r3.txt"])).unwrap(),
            ChipTestArgs { file: None, out: Some(PathBuf::from("/tmp/r3.txt")), no_cross: false }
        );
        assert!(parse_args(&v(&["concorde", "--chip-test="])).is_err());
        assert!(parse_args(&v(&["concorde", "--chip-test", "-o"])).is_err());
        assert!(parse_args(&v(&["concorde", "--chip-test", "--bogus"])).is_err());
    }

    #[test]
    fn sanitizes_chip_brand_for_filename() {
        assert_eq!(sanitize_chip_name("Apple M5 Pro"), "apple-m5-pro");
        assert_eq!(sanitize_chip_name("Apple M1 Max (Virtual)"), "apple-m1-max-virtual");
        assert_eq!(sanitize_chip_name("   "), "unknown-chip");
    }

    #[test]
    fn stress_program_silences_intentional_unwind_panic_hook() {
        assert!(STRESS_PROGRAM.contains("std::panic::take_hook()"));
        assert!(STRESS_PROGRAM.contains("std::panic::set_hook(Box::new(|_| {}))"));
        assert!(STRESS_PROGRAM.contains("std::panic::set_hook(prev)"));
    }
}
