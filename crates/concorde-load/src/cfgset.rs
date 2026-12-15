//! The set of enabled cfgs of one crate: target cfgs, features and build-script cfgs.

use crate::graph::CrateSpec;

/// `rustc --print cfg --target aarch64-apple-darwin -C opt-level=3` (with `RUSTC_BOOTSTRAP=1`, so the unstable
/// ones are listed too), in rustc's order. `debug_assertions`, `overflow_checks` and `ub_checks` are absent: the
/// std crates are built in release mode. `tests/graph_derive.rs` compares this list with the real compiler's.
pub static TARGET_CFG: &[&str] = &[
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

    /// The cfgs every crate has: the target's.
    pub fn target() -> Self {
        static BASE: std::sync::OnceLock<CfgSet> = std::sync::OnceLock::new();
        BASE.get_or_init(|| {
            let mut s = CfgSet::new();
            for c in TARGET_CFG {
                s.insert_str(c);
            }
            s
        })
        .clone()
    }

    /// The target cfgs plus `DEBUG_CFG`.
    fn target_debug() -> Self {
        static BASE_DEBUG: std::sync::OnceLock<CfgSet> = std::sync::OnceLock::new();
        BASE_DEBUG
            .get_or_init(|| {
                let mut s = Self::target();
                for c in DEBUG_CFG {
                    s.insert_str(c);
                }
                s
            })
            .clone()
    }

    /// The cfgs a std-graph crate is compiled with: the target's, its features and its build-script cfgs.
    pub fn for_std_crate(spec: &CrateSpec) -> Self {
        let mut s = Self::target();
        for f in spec.features {
            s.insert(b"feature", Some(f.as_bytes()));
        }
        for c in spec.cfgs {
            s.insert(c.as_bytes(), None);
        }
        s
    }

    /// The cfgs of a user crate: the target's, optionally the debug ones, and extra `--cfg` strings / features.
    pub fn for_user_crate(debug: bool, features: &[String], cfgs: &[String]) -> Self {
        // `panic="abort"` among the cfgs (`-C panic=abort`) replaces the target's `panic="unwind"`.
        let mut s = if cfgs.iter().any(|c| c == "panic=abort") {
            let mut s = CfgSet::new();
            for c in TARGET_CFG.iter().filter(|&&c| c != "panic=unwind") {
                s.insert_str(c);
            }
            if debug {
                for c in DEBUG_CFG {
                    s.insert_str(c);
                }
            }
            s
        } else if debug {
            Self::target_debug()
        } else {
            Self::target()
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
    }
}
