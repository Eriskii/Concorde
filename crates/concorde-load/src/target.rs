//! Target specifications and exact `rustc 1.99.1` `cfg` tables for all 7 Concorde 1.0 target triples.
//!
//! See `docs/TARGETS-1.0.md` ("Seam 1 — TargetSpec").

/// Target CPU architecture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Arch {
    Aarch64,
    X86_64,
}

impl Arch {
    pub const fn as_str(self) -> &'static str {
        match self {
            Arch::Aarch64 => "aarch64",
            Arch::X86_64 => "x86_64",
        }
    }
}

/// Target operating system.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Os {
    MacOs,
    Linux,
    None,
}

impl Os {
    pub const fn as_str(self) -> &'static str {
        match self {
            Os::MacOs => "macos",
            Os::Linux => "linux",
            Os::None => "none",
        }
    }
}

/// Target C library / environment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Env {
    None,
    Gnu,
    Musl,
}

impl Env {
    pub const fn as_str(self) -> &'static str {
        match self {
            Env::None => "",
            Env::Gnu => "gnu",
            Env::Musl => "musl",
        }
    }
}

/// Target object / executable container format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ObjFormat {
    MachO,
    Elf,
}

impl ObjFormat {
    pub const fn as_str(self) -> &'static str {
        match self {
            ObjFormat::MachO => "mach-o",
            ObjFormat::Elf => "elf",
        }
    }
}

/// Compact `Copy` target descriptor threaded across frontend, checker, lowerer, codegen, and driver.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TargetSpec {
    pub triple: &'static str,
    pub arch: Arch,
    pub os: Os,
    pub env: Env,
    pub obj: ObjFormat,
    pub sym_prefix: &'static str,
    pub page_size: u32,
    pub panic_abort_default: bool,
    pub no_std_only: bool,
}

impl Default for TargetSpec {
    fn default() -> Self {
        Self::HOST
    }
}

impl TargetSpec {
    pub const AARCH64_APPLE_DARWIN: TargetSpec = TargetSpec {
        triple: "aarch64-apple-darwin",
        arch: Arch::Aarch64,
        os: Os::MacOs,
        env: Env::None,
        obj: ObjFormat::MachO,
        sym_prefix: "_",
        page_size: 16_384,
        panic_abort_default: false,
        no_std_only: false,
    };

    pub const AARCH64_UNKNOWN_LINUX_GNU: TargetSpec = TargetSpec {
        triple: "aarch64-unknown-linux-gnu",
        arch: Arch::Aarch64,
        os: Os::Linux,
        env: Env::Gnu,
        obj: ObjFormat::Elf,
        sym_prefix: "",
        page_size: 4_096,
        panic_abort_default: false,
        no_std_only: false,
    };

    pub const AARCH64_UNKNOWN_LINUX_MUSL: TargetSpec = TargetSpec {
        triple: "aarch64-unknown-linux-musl",
        arch: Arch::Aarch64,
        os: Os::Linux,
        env: Env::Musl,
        obj: ObjFormat::Elf,
        sym_prefix: "",
        page_size: 4_096,
        panic_abort_default: false,
        no_std_only: false,
    };

    pub const AARCH64_UNKNOWN_NONE: TargetSpec = TargetSpec {
        triple: "aarch64-unknown-none",
        arch: Arch::Aarch64,
        os: Os::None,
        env: Env::None,
        obj: ObjFormat::Elf,
        sym_prefix: "",
        page_size: 4_096,
        panic_abort_default: true,
        no_std_only: true,
    };

    pub const X86_64_APPLE_DARWIN: TargetSpec = TargetSpec {
        triple: "x86_64-apple-darwin",
        arch: Arch::X86_64,
        os: Os::MacOs,
        env: Env::None,
        obj: ObjFormat::MachO,
        sym_prefix: "_",
        page_size: 4_096,
        panic_abort_default: false,
        no_std_only: false,
    };

    pub const X86_64_UNKNOWN_LINUX_GNU: TargetSpec = TargetSpec {
        triple: "x86_64-unknown-linux-gnu",
        arch: Arch::X86_64,
        os: Os::Linux,
        env: Env::Gnu,
        obj: ObjFormat::Elf,
        sym_prefix: "",
        page_size: 4_096,
        panic_abort_default: false,
        no_std_only: false,
    };

    pub const X86_64_UNKNOWN_LINUX_MUSL: TargetSpec = TargetSpec {
        triple: "x86_64-unknown-linux-musl",
        arch: Arch::X86_64,
        os: Os::Linux,
        env: Env::Musl,
        obj: ObjFormat::Elf,
        sym_prefix: "",
        page_size: 4_096,
        panic_abort_default: false,
        no_std_only: false,
    };

    /// The Apple Silicon macOS host target.
    pub const HOST: TargetSpec = Self::AARCH64_APPLE_DARWIN;

    /// All 7 Concorde 1.0 target triples.
    pub const ALL: &'static [TargetSpec] = &[
        Self::AARCH64_APPLE_DARWIN,
        Self::AARCH64_UNKNOWN_LINUX_GNU,
        Self::AARCH64_UNKNOWN_LINUX_MUSL,
        Self::AARCH64_UNKNOWN_NONE,
        Self::X86_64_APPLE_DARWIN,
        Self::X86_64_UNKNOWN_LINUX_GNU,
        Self::X86_64_UNKNOWN_LINUX_MUSL,
    ];

    /// Looks up a Concorde 1.0 target by its LLVM/rustc target triple string.
    pub fn from_triple(s: &str) -> Option<TargetSpec> {
        match s {
            "aarch64-apple-darwin" => Some(Self::AARCH64_APPLE_DARWIN),
            "aarch64-unknown-linux-gnu" => Some(Self::AARCH64_UNKNOWN_LINUX_GNU),
            "aarch64-unknown-linux-musl" => Some(Self::AARCH64_UNKNOWN_LINUX_MUSL),
            "aarch64-unknown-none" => Some(Self::AARCH64_UNKNOWN_NONE),
            "x86_64-apple-darwin" => Some(Self::X86_64_APPLE_DARWIN),
            "x86_64-unknown-linux-gnu" => Some(Self::X86_64_UNKNOWN_LINUX_GNU),
            "x86_64-unknown-linux-musl" => Some(Self::X86_64_UNKNOWN_LINUX_MUSL),
            _ => None,
        }
    }

    /// Dense index `0..Self::ALL.len()` for O(1) cache table lookup.
    pub const fn index(self) -> usize {
        match (self.arch, self.os, self.env) {
            (Arch::Aarch64, Os::MacOs, _) => 0,
            (Arch::Aarch64, Os::Linux, Env::Gnu) => 1,
            (Arch::Aarch64, Os::Linux, Env::Musl) => 2,
            (Arch::Aarch64, Os::None, _) => 3,
            (Arch::X86_64, Os::MacOs, _) => 4,
            (Arch::X86_64, Os::Linux, Env::Gnu) => 5,
            (Arch::X86_64, Os::Linux, Env::Musl) => 6,
            (Arch::Aarch64, Os::Linux, Env::None) => 1,
            (Arch::X86_64, Os::Linux, Env::None) | (Arch::X86_64, Os::None, _) => 5,
        }
    }

    pub const fn is_host(self) -> bool {
        matches!((self.arch, self.os, self.env), (Arch::Aarch64, Os::MacOs, Env::None))
    }

    pub const fn is_darwin(self) -> bool {
        matches!(self.os, Os::MacOs)
    }

    pub const fn is_linux(self) -> bool {
        matches!(self.os, Os::Linux)
    }

    pub const fn is_elf(self) -> bool {
        matches!(self.obj, ObjFormat::Elf)
    }

    pub const fn is_macho(self) -> bool {
        matches!(self.obj, ObjFormat::MachO)
    }

    /// Default panic strategy string (`"abort"` on bare-metal `-none`, `"unwind"` elsewhere).
    pub const fn default_panic_strategy(self) -> &'static str {
        if self.panic_abort_default { "abort" } else { "unwind" }
    }

    /// ELF `e_machine` constant (`EM_AARCH64 = 183`, `EM_X86_64 = 62`).
    pub const fn elf_machine(self) -> u16 {
        match self.arch {
            Arch::Aarch64 => 183,
            Arch::X86_64 => 62,
        }
    }

    /// Default dynamic loader path for `PT_INTERP` on Linux ELF targets (`None` for Mach-O and `-none`).
    pub const fn elf_interp(self) -> Option<&'static str> {
        match (self.arch, self.os, self.env) {
            (Arch::Aarch64, Os::Linux, Env::Gnu) => Some("/lib/ld-linux-aarch64.so.1"),
            (Arch::Aarch64, Os::Linux, Env::Musl) => Some("/lib/ld-musl-aarch64.so.1"),
            (Arch::X86_64, Os::Linux, Env::Gnu) => Some("/lib64/ld-linux-x86-64.so.2"),
            (Arch::X86_64, Os::Linux, Env::Musl) => Some("/lib/ld-musl-x86_64.so.1"),
            _ => None,
        }
    }

    /// Exact `RUSTC_BOOTSTRAP=1 rustc --print cfg -C opt-level=3 --target <triple>` entries in `key` / `key=value`
    /// form (without quotes), matching `CfgSet::insert_str`.
    pub const fn target_cfg(self) -> &'static [&'static str] {
        match self.index() {
            0 => CFG_AARCH64_APPLE_DARWIN,
            1 => CFG_AARCH64_UNKNOWN_LINUX_GNU,
            2 => CFG_AARCH64_UNKNOWN_LINUX_MUSL,
            3 => CFG_AARCH64_UNKNOWN_NONE,
            4 => CFG_X86_64_APPLE_DARWIN,
            5 => CFG_X86_64_UNKNOWN_LINUX_GNU,
            _ => CFG_X86_64_UNKNOWN_LINUX_MUSL,
        }
    }

    /// Exact stable `rustc --print cfg --target <triple>` entries in `key` / `key="value"` form (excluding
    /// `debug_assertions`, `panic="..."`, and `proc_macro`, which the driver emits from CLI flags).
    pub const fn print_cfg(self) -> &'static [&'static str] {
        match self.index() {
            0 => PRINT_AARCH64_APPLE_DARWIN,
            1 => PRINT_AARCH64_UNKNOWN_LINUX_GNU,
            2 => PRINT_AARCH64_UNKNOWN_LINUX_MUSL,
            3 => PRINT_AARCH64_UNKNOWN_NONE,
            4 => PRINT_X86_64_APPLE_DARWIN,
            5 => PRINT_X86_64_UNKNOWN_LINUX_GNU,
            _ => PRINT_X86_64_UNKNOWN_LINUX_MUSL,
        }
    }
}

pub(crate) const CFG_AARCH64_APPLE_DARWIN: &[&str] = &[
    "fmt_debug=full",
    "panic=unwind",
    "relocation_model=pic",
    "target_abi=",
    "target_arch=aarch64",
    "target_endian=little",
    "target_env=",
    "target_family=unix",
    "target_feature=aes",
    "target_feature=crc",
    "target_feature=dit",
    "target_feature=dotprod",
    "target_feature=dpb",
    "target_feature=dpb2",
    "target_feature=fcma",
    "target_feature=fhm",
    "target_feature=flagm",
    "target_feature=flagm2",
    "target_feature=fp16",
    "target_feature=frintts",
    "target_feature=jsconv",
    "target_feature=lor",
    "target_feature=lse",
    "target_feature=lse2",
    "target_feature=neon",
    "target_feature=paca",
    "target_feature=pacg",
    "target_feature=pan",
    "target_feature=pmuv3",
    "target_feature=ras",
    "target_feature=rcpc",
    "target_feature=rcpc2",
    "target_feature=rdm",
    "target_feature=sb",
    "target_feature=sha2",
    "target_feature=sha3",
    "target_feature=ssbs",
    "target_feature=v8.1a",
    "target_feature=v8.2a",
    "target_feature=v8.3a",
    "target_feature=v8.4a",
    "target_feature=vh",
    "target_has_atomic",
    "target_has_atomic=128",
    "target_has_atomic=16",
    "target_has_atomic=32",
    "target_has_atomic=64",
    "target_has_atomic=8",
    "target_has_atomic=ptr",
    "target_has_atomic_load_store",
    "target_has_atomic_load_store=128",
    "target_has_atomic_load_store=16",
    "target_has_atomic_load_store=32",
    "target_has_atomic_load_store=64",
    "target_has_atomic_load_store=8",
    "target_has_atomic_load_store=ptr",
    "target_has_atomic_primitive_alignment=128",
    "target_has_atomic_primitive_alignment=16",
    "target_has_atomic_primitive_alignment=32",
    "target_has_atomic_primitive_alignment=64",
    "target_has_atomic_primitive_alignment=8",
    "target_has_atomic_primitive_alignment=ptr",
    "target_has_reliable_f128",
    "target_has_reliable_f16",
    "target_has_reliable_f16_math",
    "target_has_threads",
    "target_object_format=mach-o",
    "target_os=macos",
    "target_pointer_width=64",
    "target_thread_local",
    "target_vendor=apple",
    "unix",
];

const PRINT_AARCH64_APPLE_DARWIN: &[&str] = &[
    "target_abi=\"\"",
    "target_arch=\"aarch64\"",
    "target_endian=\"little\"",
    "target_env=\"\"",
    "target_family=\"unix\"",
    "target_feature=\"aes\"",
    "target_feature=\"crc\"",
    "target_feature=\"dit\"",
    "target_feature=\"dotprod\"",
    "target_feature=\"dpb\"",
    "target_feature=\"dpb2\"",
    "target_feature=\"fcma\"",
    "target_feature=\"fhm\"",
    "target_feature=\"flagm\"",
    "target_feature=\"fp16\"",
    "target_feature=\"frintts\"",
    "target_feature=\"jsconv\"",
    "target_feature=\"lor\"",
    "target_feature=\"lse\"",
    "target_feature=\"neon\"",
    "target_feature=\"paca\"",
    "target_feature=\"pacg\"",
    "target_feature=\"pan\"",
    "target_feature=\"pmuv3\"",
    "target_feature=\"ras\"",
    "target_feature=\"rcpc\"",
    "target_feature=\"rcpc2\"",
    "target_feature=\"rdm\"",
    "target_feature=\"sb\"",
    "target_feature=\"sha2\"",
    "target_feature=\"sha3\"",
    "target_feature=\"ssbs\"",
    "target_feature=\"vh\"",
    "target_has_atomic=\"128\"",
    "target_has_atomic=\"16\"",
    "target_has_atomic=\"32\"",
    "target_has_atomic=\"64\"",
    "target_has_atomic=\"8\"",
    "target_has_atomic=\"ptr\"",
    "target_has_atomic_primitive_alignment=\"128\"",
    "target_has_atomic_primitive_alignment=\"16\"",
    "target_has_atomic_primitive_alignment=\"32\"",
    "target_has_atomic_primitive_alignment=\"64\"",
    "target_has_atomic_primitive_alignment=\"8\"",
    "target_has_atomic_primitive_alignment=\"ptr\"",
    "target_os=\"macos\"",
    "target_pointer_width=\"64\"",
    "target_vendor=\"apple\"",
    "unix",
];

const CFG_AARCH64_UNKNOWN_LINUX_GNU: &[&str] = &[
    "fmt_debug=full",
    "panic=unwind",
    "relocation_model=pic",
    "target_abi=",
    "target_arch=aarch64",
    "target_endian=little",
    "target_env=gnu",
    "target_family=unix",
    "target_feature=neon",
    "target_feature=outline-atomics",
    "target_has_atomic",
    "target_has_atomic=128",
    "target_has_atomic=16",
    "target_has_atomic=32",
    "target_has_atomic=64",
    "target_has_atomic=8",
    "target_has_atomic=ptr",
    "target_has_atomic_load_store",
    "target_has_atomic_load_store=128",
    "target_has_atomic_load_store=16",
    "target_has_atomic_load_store=32",
    "target_has_atomic_load_store=64",
    "target_has_atomic_load_store=8",
    "target_has_atomic_load_store=ptr",
    "target_has_atomic_primitive_alignment=128",
    "target_has_atomic_primitive_alignment=16",
    "target_has_atomic_primitive_alignment=32",
    "target_has_atomic_primitive_alignment=64",
    "target_has_atomic_primitive_alignment=8",
    "target_has_atomic_primitive_alignment=ptr",
    "target_has_reliable_f128",
    "target_has_reliable_f128_math",
    "target_has_reliable_f16",
    "target_has_reliable_f16_math",
    "target_has_threads",
    "target_object_format=elf",
    "target_os=linux",
    "target_pointer_width=64",
    "target_thread_local",
    "target_vendor=unknown",
    "unix",
];

const PRINT_AARCH64_UNKNOWN_LINUX_GNU: &[&str] = &[
    "target_abi=\"\"",
    "target_arch=\"aarch64\"",
    "target_endian=\"little\"",
    "target_env=\"gnu\"",
    "target_family=\"unix\"",
    "target_feature=\"neon\"",
    "target_has_atomic=\"128\"",
    "target_has_atomic=\"16\"",
    "target_has_atomic=\"32\"",
    "target_has_atomic=\"64\"",
    "target_has_atomic=\"8\"",
    "target_has_atomic=\"ptr\"",
    "target_has_atomic_primitive_alignment=\"128\"",
    "target_has_atomic_primitive_alignment=\"16\"",
    "target_has_atomic_primitive_alignment=\"32\"",
    "target_has_atomic_primitive_alignment=\"64\"",
    "target_has_atomic_primitive_alignment=\"8\"",
    "target_has_atomic_primitive_alignment=\"ptr\"",
    "target_os=\"linux\"",
    "target_pointer_width=\"64\"",
    "target_vendor=\"unknown\"",
    "unix",
];

const CFG_AARCH64_UNKNOWN_LINUX_MUSL: &[&str] = &[
    "fmt_debug=full",
    "panic=unwind",
    "relocation_model=pic",
    "target_abi=",
    "target_arch=aarch64",
    "target_endian=little",
    "target_env=musl",
    "target_family=unix",
    "target_feature=crt-static",
    "target_feature=neon",
    "target_feature=outline-atomics",
    "target_has_atomic",
    "target_has_atomic=128",
    "target_has_atomic=16",
    "target_has_atomic=32",
    "target_has_atomic=64",
    "target_has_atomic=8",
    "target_has_atomic=ptr",
    "target_has_atomic_load_store",
    "target_has_atomic_load_store=128",
    "target_has_atomic_load_store=16",
    "target_has_atomic_load_store=32",
    "target_has_atomic_load_store=64",
    "target_has_atomic_load_store=8",
    "target_has_atomic_load_store=ptr",
    "target_has_atomic_primitive_alignment=128",
    "target_has_atomic_primitive_alignment=16",
    "target_has_atomic_primitive_alignment=32",
    "target_has_atomic_primitive_alignment=64",
    "target_has_atomic_primitive_alignment=8",
    "target_has_atomic_primitive_alignment=ptr",
    "target_has_reliable_f128",
    "target_has_reliable_f16",
    "target_has_reliable_f16_math",
    "target_has_threads",
    "target_object_format=elf",
    "target_os=linux",
    "target_pointer_width=64",
    "target_thread_local",
    "target_vendor=unknown",
    "unix",
];

const PRINT_AARCH64_UNKNOWN_LINUX_MUSL: &[&str] = &[
    "target_abi=\"\"",
    "target_arch=\"aarch64\"",
    "target_endian=\"little\"",
    "target_env=\"musl\"",
    "target_family=\"unix\"",
    "target_feature=\"crt-static\"",
    "target_feature=\"neon\"",
    "target_has_atomic=\"128\"",
    "target_has_atomic=\"16\"",
    "target_has_atomic=\"32\"",
    "target_has_atomic=\"64\"",
    "target_has_atomic=\"8\"",
    "target_has_atomic=\"ptr\"",
    "target_has_atomic_primitive_alignment=\"128\"",
    "target_has_atomic_primitive_alignment=\"16\"",
    "target_has_atomic_primitive_alignment=\"32\"",
    "target_has_atomic_primitive_alignment=\"64\"",
    "target_has_atomic_primitive_alignment=\"8\"",
    "target_has_atomic_primitive_alignment=\"ptr\"",
    "target_os=\"linux\"",
    "target_pointer_width=\"64\"",
    "target_vendor=\"unknown\"",
    "unix",
];

const CFG_AARCH64_UNKNOWN_NONE: &[&str] = &[
    "fmt_debug=full",
    "panic=abort",
    "relocation_model=static",
    "target_abi=",
    "target_arch=aarch64",
    "target_endian=little",
    "target_env=",
    "target_feature=neon",
    "target_has_atomic",
    "target_has_atomic=128",
    "target_has_atomic=16",
    "target_has_atomic=32",
    "target_has_atomic=64",
    "target_has_atomic=8",
    "target_has_atomic=ptr",
    "target_has_atomic_load_store",
    "target_has_atomic_load_store=128",
    "target_has_atomic_load_store=16",
    "target_has_atomic_load_store=32",
    "target_has_atomic_load_store=64",
    "target_has_atomic_load_store=8",
    "target_has_atomic_load_store=ptr",
    "target_has_atomic_primitive_alignment=128",
    "target_has_atomic_primitive_alignment=16",
    "target_has_atomic_primitive_alignment=32",
    "target_has_atomic_primitive_alignment=64",
    "target_has_atomic_primitive_alignment=8",
    "target_has_atomic_primitive_alignment=ptr",
    "target_has_reliable_f128",
    "target_has_reliable_f16",
    "target_has_reliable_f16_math",
    "target_has_threads",
    "target_object_format=elf",
    "target_os=none",
    "target_pointer_width=64",
    "target_vendor=unknown",
];

const PRINT_AARCH64_UNKNOWN_NONE: &[&str] = &[
    "target_abi=\"\"",
    "target_arch=\"aarch64\"",
    "target_endian=\"little\"",
    "target_env=\"\"",
    "target_feature=\"neon\"",
    "target_has_atomic=\"128\"",
    "target_has_atomic=\"16\"",
    "target_has_atomic=\"32\"",
    "target_has_atomic=\"64\"",
    "target_has_atomic=\"8\"",
    "target_has_atomic=\"ptr\"",
    "target_has_atomic_primitive_alignment=\"128\"",
    "target_has_atomic_primitive_alignment=\"16\"",
    "target_has_atomic_primitive_alignment=\"32\"",
    "target_has_atomic_primitive_alignment=\"64\"",
    "target_has_atomic_primitive_alignment=\"8\"",
    "target_has_atomic_primitive_alignment=\"ptr\"",
    "target_os=\"none\"",
    "target_pointer_width=\"64\"",
    "target_vendor=\"unknown\"",
];

const CFG_X86_64_APPLE_DARWIN: &[&str] = &[
    "fmt_debug=full",
    "panic=unwind",
    "relocation_model=pic",
    "target_abi=",
    "target_arch=x86_64",
    "target_endian=little",
    "target_env=",
    "target_family=unix",
    "target_feature=cmpxchg16b",
    "target_feature=fxsr",
    "target_feature=lahfsahf",
    "target_feature=sse",
    "target_feature=sse2",
    "target_feature=sse3",
    "target_feature=sse4.1",
    "target_feature=ssse3",
    "target_feature=x87",
    "target_has_atomic",
    "target_has_atomic=128",
    "target_has_atomic=16",
    "target_has_atomic=32",
    "target_has_atomic=64",
    "target_has_atomic=8",
    "target_has_atomic=ptr",
    "target_has_atomic_load_store",
    "target_has_atomic_load_store=128",
    "target_has_atomic_load_store=16",
    "target_has_atomic_load_store=32",
    "target_has_atomic_load_store=64",
    "target_has_atomic_load_store=8",
    "target_has_atomic_load_store=ptr",
    "target_has_atomic_primitive_alignment=128",
    "target_has_atomic_primitive_alignment=16",
    "target_has_atomic_primitive_alignment=32",
    "target_has_atomic_primitive_alignment=64",
    "target_has_atomic_primitive_alignment=8",
    "target_has_atomic_primitive_alignment=ptr",
    "target_has_reliable_f128",
    "target_has_reliable_f16",
    "target_has_reliable_f16_math",
    "target_has_threads",
    "target_object_format=mach-o",
    "target_os=macos",
    "target_pointer_width=64",
    "target_thread_local",
    "target_vendor=apple",
    "unix",
];

const PRINT_X86_64_APPLE_DARWIN: &[&str] = &[
    "target_abi=\"\"",
    "target_arch=\"x86_64\"",
    "target_endian=\"little\"",
    "target_env=\"\"",
    "target_family=\"unix\"",
    "target_feature=\"cmpxchg16b\"",
    "target_feature=\"fxsr\"",
    "target_feature=\"sse\"",
    "target_feature=\"sse2\"",
    "target_feature=\"sse3\"",
    "target_feature=\"sse4.1\"",
    "target_feature=\"ssse3\"",
    "target_has_atomic=\"128\"",
    "target_has_atomic=\"16\"",
    "target_has_atomic=\"32\"",
    "target_has_atomic=\"64\"",
    "target_has_atomic=\"8\"",
    "target_has_atomic=\"ptr\"",
    "target_has_atomic_primitive_alignment=\"128\"",
    "target_has_atomic_primitive_alignment=\"16\"",
    "target_has_atomic_primitive_alignment=\"32\"",
    "target_has_atomic_primitive_alignment=\"64\"",
    "target_has_atomic_primitive_alignment=\"8\"",
    "target_has_atomic_primitive_alignment=\"ptr\"",
    "target_os=\"macos\"",
    "target_pointer_width=\"64\"",
    "target_vendor=\"apple\"",
    "unix",
];

const CFG_X86_64_UNKNOWN_LINUX_GNU: &[&str] = &[
    "fmt_debug=full",
    "panic=unwind",
    "relocation_model=pic",
    "target_abi=",
    "target_arch=x86_64",
    "target_endian=little",
    "target_env=gnu",
    "target_family=unix",
    "target_feature=fxsr",
    "target_feature=sse",
    "target_feature=sse2",
    "target_feature=x87",
    "target_has_atomic",
    "target_has_atomic=16",
    "target_has_atomic=32",
    "target_has_atomic=64",
    "target_has_atomic=8",
    "target_has_atomic=ptr",
    "target_has_atomic_load_store",
    "target_has_atomic_load_store=16",
    "target_has_atomic_load_store=32",
    "target_has_atomic_load_store=64",
    "target_has_atomic_load_store=8",
    "target_has_atomic_load_store=ptr",
    "target_has_atomic_primitive_alignment=16",
    "target_has_atomic_primitive_alignment=32",
    "target_has_atomic_primitive_alignment=64",
    "target_has_atomic_primitive_alignment=8",
    "target_has_atomic_primitive_alignment=ptr",
    "target_has_reliable_f128",
    "target_has_reliable_f16",
    "target_has_reliable_f16_math",
    "target_has_threads",
    "target_object_format=elf",
    "target_os=linux",
    "target_pointer_width=64",
    "target_thread_local",
    "target_vendor=unknown",
    "unix",
];

const PRINT_X86_64_UNKNOWN_LINUX_GNU: &[&str] = &[
    "target_abi=\"\"",
    "target_arch=\"x86_64\"",
    "target_endian=\"little\"",
    "target_env=\"gnu\"",
    "target_family=\"unix\"",
    "target_feature=\"fxsr\"",
    "target_feature=\"sse\"",
    "target_feature=\"sse2\"",
    "target_has_atomic=\"16\"",
    "target_has_atomic=\"32\"",
    "target_has_atomic=\"64\"",
    "target_has_atomic=\"8\"",
    "target_has_atomic=\"ptr\"",
    "target_has_atomic_primitive_alignment=\"16\"",
    "target_has_atomic_primitive_alignment=\"32\"",
    "target_has_atomic_primitive_alignment=\"64\"",
    "target_has_atomic_primitive_alignment=\"8\"",
    "target_has_atomic_primitive_alignment=\"ptr\"",
    "target_os=\"linux\"",
    "target_pointer_width=\"64\"",
    "target_vendor=\"unknown\"",
    "unix",
];

const CFG_X86_64_UNKNOWN_LINUX_MUSL: &[&str] = &[
    "fmt_debug=full",
    "panic=unwind",
    "relocation_model=pic",
    "target_abi=",
    "target_arch=x86_64",
    "target_endian=little",
    "target_env=musl",
    "target_family=unix",
    "target_feature=crt-static",
    "target_feature=fxsr",
    "target_feature=sse",
    "target_feature=sse2",
    "target_feature=x87",
    "target_has_atomic",
    "target_has_atomic=16",
    "target_has_atomic=32",
    "target_has_atomic=64",
    "target_has_atomic=8",
    "target_has_atomic=ptr",
    "target_has_atomic_load_store",
    "target_has_atomic_load_store=16",
    "target_has_atomic_load_store=32",
    "target_has_atomic_load_store=64",
    "target_has_atomic_load_store=8",
    "target_has_atomic_load_store=ptr",
    "target_has_atomic_primitive_alignment=16",
    "target_has_atomic_primitive_alignment=32",
    "target_has_atomic_primitive_alignment=64",
    "target_has_atomic_primitive_alignment=8",
    "target_has_atomic_primitive_alignment=ptr",
    "target_has_reliable_f128",
    "target_has_reliable_f16",
    "target_has_reliable_f16_math",
    "target_has_threads",
    "target_object_format=elf",
    "target_os=linux",
    "target_pointer_width=64",
    "target_thread_local",
    "target_vendor=unknown",
    "unix",
];

const PRINT_X86_64_UNKNOWN_LINUX_MUSL: &[&str] = &[
    "target_abi=\"\"",
    "target_arch=\"x86_64\"",
    "target_endian=\"little\"",
    "target_env=\"musl\"",
    "target_family=\"unix\"",
    "target_feature=\"crt-static\"",
    "target_feature=\"fxsr\"",
    "target_feature=\"sse\"",
    "target_feature=\"sse2\"",
    "target_has_atomic=\"16\"",
    "target_has_atomic=\"32\"",
    "target_has_atomic=\"64\"",
    "target_has_atomic=\"8\"",
    "target_has_atomic=\"ptr\"",
    "target_has_atomic_primitive_alignment=\"16\"",
    "target_has_atomic_primitive_alignment=\"32\"",
    "target_has_atomic_primitive_alignment=\"64\"",
    "target_has_atomic_primitive_alignment=\"8\"",
    "target_has_atomic_primitive_alignment=\"ptr\"",
    "target_os=\"linux\"",
    "target_pointer_width=\"64\"",
    "target_vendor=\"unknown\"",
    "unix",
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_indices() {
        assert_eq!(TargetSpec::ALL.len(), 7);
        for (i, &t) in TargetSpec::ALL.iter().enumerate() {
            assert_eq!(t.index(), i, "index mismatch for {}", t.triple);
            assert_eq!(TargetSpec::from_triple(t.triple), Some(t));
            assert!(!t.target_cfg().is_empty());
            assert!(!t.print_cfg().is_empty());
        }
        assert_eq!(TargetSpec::from_triple("unknown-unknown-unknown"), None);
        assert!(TargetSpec::HOST.is_host());
        assert!(TargetSpec::AARCH64_UNKNOWN_NONE.no_std_only);
        assert!(TargetSpec::AARCH64_UNKNOWN_NONE.panic_abort_default);
        assert_eq!(TargetSpec::AARCH64_APPLE_DARWIN.sym_prefix, "_");
        assert_eq!(TargetSpec::AARCH64_UNKNOWN_LINUX_GNU.sym_prefix, "");
        assert_eq!(TargetSpec::AARCH64_APPLE_DARWIN.page_size, 16_384);
        assert_eq!(TargetSpec::AARCH64_UNKNOWN_LINUX_GNU.page_size, 4_096);
        assert_eq!(TargetSpec::X86_64_APPLE_DARWIN.page_size, 4_096);
    }

    #[test]
    fn cfg_tables_match_rustc() {
        let Ok(rustc_out) = std::process::Command::new("rustc").arg("--version").output() else {
            return;
        };
        if !rustc_out.status.success() {
            return;
        }
        let ver = String::from_utf8_lossy(&rustc_out.stdout);
        let is_199 = ver.contains("rustc 1.99.");
        for &t in TargetSpec::ALL {
            let boot = std::process::Command::new("rustc")
                .env("RUSTC_BOOTSTRAP", "1")
                .args(["--print", "cfg", "-C", "opt-level=3", "--target", t.triple])
                .output()
                .expect("rustc bootstrap cfg");
            assert!(boot.status.success(), "rustc failed for {}", t.triple);
            let want_boot: Vec<String> = String::from_utf8(boot.stdout)
                .unwrap()
                .lines()
                .map(|l| l.replace('"', ""))
                .collect();
            let got_boot: Vec<String> = t.target_cfg().iter().map(|s| (*s).to_string()).collect();
            if is_199 {
                assert_eq!(got_boot, want_boot, "target_cfg mismatch for {}", t.triple);
            } else {
                for c in &got_boot {
                    assert!(
                        want_boot.contains(c),
                        "target_cfg entry `{c}` missing from {} for {}",
                        ver.trim(),
                        t.triple
                    );
                }
            }

            let stable = std::process::Command::new("rustc")
                .args(["--print", "cfg", "--target", t.triple])
                .output()
                .expect("rustc stable cfg");
            assert!(stable.status.success(), "rustc stable failed for {}", t.triple);
            let want_stable: Vec<String> = String::from_utf8(stable.stdout)
                .unwrap()
                .lines()
                .filter(|l| *l != "debug_assertions" && !l.starts_with("panic="))
                .map(|l| l.to_string())
                .collect();
            let got_stable: Vec<String> = t.print_cfg().iter().map(|s| (*s).to_string()).collect();
            assert_eq!(got_stable, want_stable, "print_cfg mismatch for {}", t.triple);
        }
    }
}
