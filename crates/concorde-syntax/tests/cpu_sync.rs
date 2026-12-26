//! The CPU interpreter, classifier, token-tree and relocation code (`src/cpu/`) are ports of the shaders. This test
//! fails when one of them changes, as a reminder to port the change before the CPU path silently diverges (the
//! exactness tests in `cpu_exact`, `cpu_bodies` and `cpu_errors` then confirm the port).
//!
//! After porting, update the hashes below with the ones the failure message prints. The command buffer's fuel (the pool
//! `ctl[CTL_POOL]` and the path budget `ctl[CTL_PATH]`: `fuel_take` in `parse.metal`, `parse_look.metal`,
//! `parse_split.metal` and `arena.metal`) has no CPU port: it only ends runaway work, which fails the parse, so it never
//! changes a result the CPU must match; the unit budget (`isa::unit_fuel`) is ported.
//!
//! | shader               | ported in |
//! | -------------------- | --------- |
//! | `parse.metal`        | `cpu/exec.rs`, `cpu/split.rs` (`SPLITIF`) |
//! | `parse_look.metal`   | `cpu/look.rs`, `cpu/native.rs` |
//! | `parse_split.metal`  | `cpu/split.rs` |
//! | `arena.metal`        | `cpu/phases.rs` (counts, positions, relocation, body table), `cpu/run.rs`; `deep.rs` (`queue_twin`: `syn_deep_queue`), `frags.rs` (`frag_trees`: `syn_frag_seeds`) |
//! | `tokens.metal`       | `cpu/classify.rs`, `cpu/classify_neon.rs`, `cpu/trees.rs` |

/// FNV-1a over the bytes of a shader.
fn fnv1a(s: &str) -> u64 {
    s.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3))
}

const SHADERS: [(&str, &str, u64); 5] = [
    ("parse.metal", include_str!("../shaders/parse.metal"), 0xee8d10c458beca56),
    ("parse_look.metal", include_str!("../shaders/parse_look.metal"), 0xda5fa150bc5b651a),
    ("parse_split.metal", include_str!("../shaders/parse_split.metal"), 0x70aa5bf0ffe45dda),
    ("arena.metal", include_str!("../shaders/arena.metal"), 0x54dd8a6633e69a11),
    ("tokens.metal", include_str!("../shaders/tokens.metal"), 0xf2bf2e80986a6c75),
];

#[test]
fn cpu_ports_match_the_shaders_they_were_written_against() {
    let stale: Vec<String> = SHADERS
        .iter()
        .filter(|(_, text, expected)| fnv1a(text) != *expected)
        .map(|(name, text, _)| format!("{name} {:#018x}", fnv1a(text)))
        .collect();
    assert!(
        stale.is_empty(),
        "shaders changed (their hashes now: {}): port the change to src/cpu/ (see the table at the top of this \
         file), run the cpu_exact, cpu_bodies and cpu_errors tests, then set the hashes in `SHADERS`",
        stale.join(", ")
    );
}
