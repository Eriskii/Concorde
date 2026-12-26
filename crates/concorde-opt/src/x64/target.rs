//! What the x86_64 back end generates code for: the operating system's conventions and the CPU's instructions.

use crate::OptTarget;

/// Instruction set extensions code may use, beyond the SSE2 every x86_64 CPU has.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct X64Features(u16);

impl X64Features {
    pub const SSE3: X64Features = X64Features(1);
    pub const SSSE3: X64Features = X64Features(1 << 1);
    pub const SSE41: X64Features = X64Features(1 << 2);
    pub const SSE42: X64Features = X64Features(1 << 3);
    pub const POPCNT: X64Features = X64Features(1 << 4);
    pub const LZCNT: X64Features = X64Features(1 << 5);
    pub const BMI1: X64Features = X64Features(1 << 6);
    pub const BMI2: X64Features = X64Features(1 << 7);
    pub const MOVBE: X64Features = X64Features(1 << 8);
    pub const AVX: X64Features = X64Features(1 << 9);
    pub const AVX2: X64Features = X64Features(1 << 10);
    pub const FMA: X64Features = X64Features(1 << 11);

    /// rustc's baseline of the Linux targets (`x86-64`): nothing beyond SSE2.
    pub const LINUX: X64Features = X64Features(0);
    /// rustc's baseline of `x86_64-apple-darwin` (`penryn`).
    pub const MACOS: X64Features = X64Features(Self::SSE3.0 | Self::SSSE3.0 | Self::SSE41.0);
    /// `x86-64-v3` microarchitecture level (Haswell / Zen 1+): SSE4.2 + POPCNT + LZCNT + BMI1 + BMI2 + MOVBE + AVX + AVX2 + FMA.
    /// Strictly opt-in; NEVER enabled on `LINUX` or Rosetta 2 `MACOS` baselines!
    pub const V3: X64Features = X64Features(
        Self::MACOS.0
            | Self::SSE42.0
            | Self::POPCNT.0
            | Self::LZCNT.0
            | Self::BMI1.0
            | Self::BMI2.0
            | Self::MOVBE.0
            | Self::AVX.0
            | Self::AVX2.0
            | Self::FMA.0,
    );

    /// The extension rustc's `-C target-feature` calls `name`, with those it implies; none for a name the back end has
    /// no use for.
    pub fn named(name: &str) -> X64Features {
        let bits = match name {
            "sse3" => Self::SSE3.0,
            "ssse3" => Self::SSE3.0 | Self::SSSE3.0,
            "sse4.1" => Self::MACOS.0,
            "sse4.2" => Self::MACOS.0 | Self::SSE42.0,
            "avx" => Self::MACOS.0 | Self::SSE42.0 | Self::AVX.0,
            "avx2" => Self::MACOS.0 | Self::SSE42.0 | Self::AVX.0 | Self::AVX2.0,
            "fma" => Self::MACOS.0 | Self::SSE42.0 | Self::AVX.0 | Self::FMA.0,
            "x86-64-v3" => Self::V3.0,
            "popcnt" => Self::POPCNT.0,
            "lzcnt" => Self::LZCNT.0,
            "bmi1" => Self::BMI1.0,
            "bmi2" => Self::BMI2.0,
            "movbe" => Self::MOVBE.0,
            _ => 0,
        };
        X64Features(bits)
    }

    #[inline]
    pub const fn has(self, f: X64Features) -> bool {
        self.0 & f.0 == f.0
    }

    #[must_use]
    pub const fn with(self, f: X64Features) -> X64Features {
        X64Features(self.0 | f.0)
    }

    /// Without `f`'s own bits. rustc also turns off what needs `f`, which are the later SSE/AVX/FMA levels here.
    #[must_use]
    pub const fn without(self, f: X64Features) -> X64Features {
        const LADDER: u16 = X64Features::SSE3.0
            | X64Features::SSSE3.0
            | X64Features::SSE41.0
            | X64Features::SSE42.0
            | X64Features::AVX.0
            | X64Features::AVX2.0;
        let lad = f.0 & LADDER;
        let above = if lad == 0 {
            0
        } else if (lad & Self::AVX2.0) != 0 {
            Self::AVX2.0
        } else if (lad & Self::AVX.0) != 0 {
            Self::AVX.0 | Self::AVX2.0 | Self::FMA.0
        } else if (lad & Self::SSE42.0) != 0 {
            Self::SSE42.0 | Self::AVX.0 | Self::AVX2.0 | Self::FMA.0
        } else if (lad & Self::SSE41.0) != 0 {
            Self::SSE41.0 | Self::SSE42.0 | Self::AVX.0 | Self::AVX2.0 | Self::FMA.0
        } else if (lad & Self::SSSE3.0) != 0 {
            Self::SSSE3.0 | Self::SSE41.0 | Self::SSE42.0 | Self::AVX.0 | Self::AVX2.0 | Self::FMA.0
        } else {
            Self::SSE3.0 | Self::SSSE3.0 | Self::SSE41.0 | Self::SSE42.0 | Self::AVX.0 | Self::AVX2.0 | Self::FMA.0
        };
        // `named("fma")` implies `MACOS | SSE42 | AVX | FMA`; disabling `fma` alone removes only `FMA`, not `AVX`.
        let kill_ladder = if (f.0 & Self::FMA.0) != 0
            && (f.0 & Self::AVX2.0) == 0
            && (f.0 & !Self::FMA.0) == (Self::MACOS.0 | Self::SSE42.0 | Self::AVX.0)
        {
            Self::FMA.0
        } else {
            above | (f.0 & Self::FMA.0)
        };
        X64Features(self.0 & !(f.0 & !(LADDER | Self::FMA.0)) & !kill_ladder)
    }
}

/// Conventions and instructions of one compilation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct X64Target {
    /// Darwin (thread-local variables through `__thread_vars` descriptors) rather than Linux (`fs:`).
    pub macos: bool,
    /// Linux code of a library (`.so`, `.a`): thread-local variables through TLSDESC descriptors.
    pub lib: bool,
    pub features: X64Features,
}

impl X64Target {
    pub const LINUX: X64Target = X64Target { macos: false, lib: false, features: X64Features::LINUX };
    pub const MACOS: X64Target = X64Target { macos: true, lib: false, features: X64Features::MACOS };

    /// `t` with its baseline CPU; `None` if it is no x86_64 target.
    pub fn baseline(t: OptTarget) -> Option<X64Target> {
        match t {
            OptTarget::X86_64Macos => Some(Self::MACOS),
            OptTarget::X86_64Linux => Some(Self::LINUX),
            OptTarget::Arm64Macos | OptTarget::Arm64Linux => None,
        }
    }

    #[inline]
    pub const fn has(self, f: X64Features) -> bool {
        self.features.has(f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn features_imply_and_remove_levels() {
        let v = X64Features::named("sse4.2");
        assert!(v.has(X64Features::SSE41) && v.has(X64Features::SSSE3) && v.has(X64Features::SSE3));
        let m = X64Features::MACOS.with(X64Features::POPCNT);
        assert_eq!(m.without(X64Features::named("ssse3")), X64Features::SSE3.with(X64Features::POPCNT));
        assert_eq!(m.without(X64Features::POPCNT), X64Features::MACOS);
        assert_eq!(X64Features::named("neon"), X64Features::LINUX);
        assert_eq!(X64Target::baseline(OptTarget::X86_64Linux), Some(X64Target::LINUX));
        assert_eq!(X64Target::baseline(OptTarget::Arm64Macos), None);

        // `x86-64-v3` (`AVX`/`AVX2`/`FMA`/`BMI1`/`BMI2`): strictly opt-in, NEVER on `LINUX` or Rosetta 2 `MACOS`!
        let v3 = X64Features::named("x86-64-v3");
        assert_eq!(v3, X64Features::V3);
        assert!(v3.has(X64Features::AVX) && v3.has(X64Features::AVX2) && v3.has(X64Features::FMA));
        assert!(v3.has(X64Features::BMI1) && v3.has(X64Features::BMI2) && v3.has(X64Features::POPCNT));
        assert!(!X64Features::MACOS.has(X64Features::AVX) && !X64Features::MACOS.has(X64Features::BMI2));
        assert!(!X64Features::LINUX.has(X64Features::AVX) && !X64Features::LINUX.has(X64Features::FMA));
        // Removing `fma` keeps `avx`/`avx2`; removing `avx` removes `avx2` and `fma` too while keeping `sse4.2`.
        let no_fma = v3.without(X64Features::named("fma"));
        assert!(!no_fma.has(X64Features::FMA) && no_fma.has(X64Features::AVX) && no_fma.has(X64Features::AVX2));
        let no_avx = v3.without(X64Features::named("avx"));
        assert!(!no_avx.has(X64Features::AVX) && !no_avx.has(X64Features::AVX2) && !no_avx.has(X64Features::FMA));
        assert!(no_avx.has(X64Features::SSE42) && no_avx.has(X64Features::BMI2));
    }
}
