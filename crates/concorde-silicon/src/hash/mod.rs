//! Hash functions on the CPU's crypto and CRC units, beside the ones Concorde uses today (`base`), with the same
//! contracts so a hot path can swap one for the other. Everything is deterministic: no random seed anywhere.

pub mod aes;
pub mod base;
pub mod crc;

/// The crypto and CRC features this CPU reports at run time, by name (`is_aarch64_feature_detected!`).
pub fn features() -> Vec<(&'static str, bool)> {
    use std::arch::is_aarch64_feature_detected as has;
    vec![
        ("aes", has!("aes")),
        ("pmull", has!("pmull")),
        ("sha2", has!("sha2")),
        ("sha3", has!("sha3")),
        ("crc", has!("crc")),
        ("sm4", has!("sm4")),
    ]
}

/// Whether every unit the fast paths here use is present (they are compiled in for this target; a CPU without them
/// would fault, so the probes check this first).
pub fn usable() -> bool {
    use std::arch::is_aarch64_feature_detected as has;
    has!("aes") && has!("crc") && has!("pmull") && has!("sha3")
}
