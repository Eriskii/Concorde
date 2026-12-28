//! The set of enabled cfgs of one crate: target cfgs, features and build-script cfgs.

use crate::graph::CrateSpec;
use crate::target::{CFG_AARCH64_APPLE_DARWIN, TargetSpec};

/// `rustc --print cfg --target aarch64-apple-darwin -C opt-level=3` (with `RUSTC_BOOTSTRAP=1`, so the unstable
/// ones are listed too), in rustc's order. `debug_assertions`, `overflow_checks` and `ub_checks` are absent: the
/// std crates are built in release mode. For any target, use [`TargetSpec::target_cfg`].
pub static TARGET_CFG: &[&str] = CFG_AARCH64_APPLE_DARWIN;

/// Cfgs rustc adds for an unoptimized build with debug assertions (its default): what a user crate gets.
pub static DEBUG_CFG: &[&str] = &["debug_assertions", "overflow_checks", "ub_checks"];

/// A set of `key` / `key="value"` cfgs, looked up by bytes (no allocation, no interning). All text lives in one
/// buffer, so cloning the base set of the target and adding a crate's features costs three small copies.
#[derive(Clone, Debug, Default)]
pub struct CfgSet {
    data: Vec<u8>,
    ents: Vec<Ent>,
    /// Open-addressing table of `entry index + 1` (0 is empty), a power of two long.
    slots: Vec<u16>,
}

#[derive(Clone, Copy, Debug)]
struct Ent {
    off: u32,
    klen: u16,
    /// `NO_VALUE` for a bare key.
    vlen: u16,
}

const NO_VALUE: u16 = u16::MAX;

fn hash(key: &[u8], value: Option<&[u8]>) -> usize {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in key.iter().chain(&[0xff]).chain(value.unwrap_or(&[])) {
        h = (h ^ b as u64).wrapping_mul(0x0100_0000_01b3);
    }
    (h ^ (h >> 29)) as usize
}

impl CfgSet {
    pub fn new() -> Self {
        Self::default()
    }

    fn parts(&self, e: Ent) -> (&[u8], Option<&[u8]>) {
        let k = &self.data[e.off as usize..e.off as usize + e.klen as usize];
        let v = (e.vlen != NO_VALUE).then(|| &self.data[e.off as usize + e.klen as usize..][..e.vlen as usize]);
        (k, v)
    }

    /// Adds `key` or `key=value` (the textual form `rustc --print cfg` uses, without quotes).
    pub fn insert_str(&mut self, s: &str) {
        match s.split_once('=') {
            Some((k, v)) => self.insert(k.as_bytes(), Some(v.as_bytes())),
            None => self.insert(s.as_bytes(), None),
        }
    }

    pub fn insert(&mut self, key: &[u8], value: Option<&[u8]>) {
        if self.contains(key, value) {
            return;
        }
        let off = self.data.len() as u32;
        self.data.extend_from_slice(key);
        self.data.extend_from_slice(value.unwrap_or(&[]));
        self.ents.push(Ent { off, klen: key.len() as u16, vlen: value.map_or(NO_VALUE, |v| v.len() as u16) });
        let want = (self.ents.len() * 2).next_power_of_two().max(16);
        if want != self.slots.len() {
            self.slots = vec![0; want];
            for i in 0..self.ents.len() {
                self.place(i);
            }
        } else {
            self.place(self.ents.len() - 1);
        }
    }

    fn place(&mut self, i: usize) {
        let mask = self.slots.len() - 1;
        let (k, v) = self.parts(self.ents[i]);
        let mut s = hash(k, v) & mask;
        while self.slots[s] != 0 {
            s = (s + 1) & mask;
        }
        self.slots[s] = i as u16 + 1;
    }

    pub fn contains(&self, key: &[u8], value: Option<&[u8]>) -> bool {
        if self.slots.is_empty() {
            return false;
        }
        let mask = self.slots.len() - 1;
        let mut s = hash(key, value) & mask;
        loop {
            match self.slots[s] {
                0 => return false,
                e => {
                    let (k, v) = self.parts(self.ents[e as usize - 1]);
                    if k == key && v == value {
                        return true;
                    }
                }
            }
            s = (s + 1) & mask;
        }
    }

    /// Number of entries.
    pub fn len(&self) -> usize {
        self.ents.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ents.is_empty()
    }

    /// Entries as the textual `key` / `key=value` forms, in insertion order.
    pub fn to_strings(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(self.ents.len());
        for &e in &self.ents {
            let (k, v) = self.parts(e);
            match (std::str::from_utf8(k), v) {
                (Ok(ks), None) => out.push(ks.to_owned()),
                (Ok(ks), Some(vb)) => match std::str::from_utf8(vb) {
                    Ok(vs) => {
                        let mut s = String::with_capacity(ks.len() + 1 + vs.len());
                        s.push_str(ks);
                        s.push('=');
                        s.push_str(vs);
                        out.push(s);
                    }
                    Err(_) => out.push(format!("{ks}={}", String::from_utf8_lossy(vb))),
                },
                (Err(_), None) => out.push(String::from_utf8_lossy(k).into_owned()),
                (Err(_), Some(vb)) => {
                    out.push(format!("{}={}", String::from_utf8_lossy(k), String::from_utf8_lossy(vb)));
                }
            }
        }
        out
    }

    /// The cfgs every crate has on the host target (`aarch64-apple-darwin`).
    pub fn target() -> Self {
        Self::for_target(TargetSpec::HOST)
    }

    /// The cfgs every crate has on `target`.
    pub fn for_target(target: TargetSpec) -> Self {
        static BASE: [std::sync::OnceLock<CfgSet>; TargetSpec::ALL.len()] =
            [const { std::sync::OnceLock::new() }; TargetSpec::ALL.len()];
        BASE[target.index()]
            .get_or_init(|| {
                let mut s = CfgSet::new();
                for c in target.target_cfg() {
                    s.insert_str(c);
                }
                s
            })
            .clone()
    }

    /// The target cfgs plus `DEBUG_CFG`.
    pub fn for_target_debug(target: TargetSpec) -> Self {
        static BASE_DEBUG: [std::sync::OnceLock<CfgSet>; TargetSpec::ALL.len()] =
            [const { std::sync::OnceLock::new() }; TargetSpec::ALL.len()];
        BASE_DEBUG[target.index()]
            .get_or_init(|| {
                let mut s = Self::for_target(target);
                for c in DEBUG_CFG {
                    s.insert_str(c);
                }
                s
            })
            .clone()
    }

    /// The cfgs a std-graph crate is compiled with on `target`: the target's, its features and its build-script cfgs.
    pub fn for_std_crate_target(spec: &CrateSpec, target: TargetSpec) -> Self {
        let mut s = Self::for_target(target);
        for f in spec.features {
            s.insert(b"feature", Some(f.as_bytes()));
        }
        if target.no_std_only && spec.name == "compiler_builtins" {
            // `compiler-builtins/build.rs` forces `feature="mem"` on `*-none` targets (no libc memcpy/memset).
            s.insert(b"feature", Some(b"mem"));
        }
        for c in spec.cfgs {
            s.insert(c.as_bytes(), None);
        }
        s
    }

    /// The cfgs of a user crate on the host target: the target's, optionally the debug ones, and extra `--cfg` / features.
    pub fn for_user_crate(debug: bool, features: &[String], cfgs: &[String]) -> Self {
        Self::for_user_crate_target(TargetSpec::HOST, debug, features, cfgs)
    }

    /// The cfgs of a user crate on `target`: the target's, optionally the debug ones, and extra `--cfg` strings / features.
    pub fn for_user_crate_target(target: TargetSpec, debug: bool, features: &[String], cfgs: &[String]) -> Self {
        // Explicit `panic=abort` or `panic=unwind` among the cfgs (`-C panic=...`) replaces the target's default panic cfg.
        let override_panic = cfgs.iter().any(|c| c == "panic=abort" || c == "panic=unwind");
        let mut s = if override_panic {
            let mut s = CfgSet::new();
            for c in target.target_cfg().iter().filter(|&&c| c != "panic=unwind" && c != "panic=abort") {
                s.insert_str(c);
            }
            if debug {
                for c in DEBUG_CFG {
                    s.insert_str(c);
                }
            }
            s
        } else if debug {
            Self::for_target_debug(target)
        } else {
            Self::for_target(target)
        };
        for f in features {
            s.insert(b"feature", Some(f.as_bytes()));
        }
        for c in cfgs {
            s.insert_str(c);
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookup() {
        let mut s = CfgSet::new();
        for c in TARGET_CFG {
            s.insert_str(c);
        }
        assert!(s.contains(b"unix", None));
        assert!(s.contains(b"target_os", Some(b"macos")));
        assert!(!s.contains(b"target_os", Some(b"linux")));
        assert!(!s.contains(b"target_os", None));
        assert!(s.contains(b"target_abi", Some(b"")));
        assert!(!s.contains(b"debug_assertions", None));
        assert!(s.contains(b"target_has_atomic", None) && s.contains(b"target_has_atomic", Some(b"ptr")));
        for &t in TargetSpec::ALL {
            let rel = CfgSet::for_target(t);
            let dbg = CfgSet::for_target_debug(t);
            assert!(rel.contains(b"target_os", Some(t.os.as_str().as_bytes())));
            assert!(dbg.contains(b"debug_assertions", None));
        }
    }
}
