//! Encoder check: assemble the recorded text of every stencil with clang and compare to the encoded words.

use super::*;
use std::process::Command;

fn clang_words(text: &str, tag: &str) -> Vec<u32> {
    let dir = std::env::temp_dir().join(format!("concorde-codegen-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let s = dir.join("t.s");
    let o = dir.join("t.o");
    std::fs::write(&s, text).unwrap();
    let st = Command::new("clang")
        .args(["-c", "-x", "assembler", "-target", "arm64-apple-macos14"])
        .arg(&s)
        .arg("-o")
        .arg(&o)
        .output()
        .unwrap();
    assert!(st.status.success(), "clang failed:\n{}", String::from_utf8_lossy(&st.stderr));
    let out = Command::new("otool").arg("-t").arg(&o).output().unwrap();
    let dump = String::from_utf8_lossy(&out.stdout).to_string();
    let mut words = Vec::new();
    for line in dump.lines().skip(2) {
        for tok in line.split_whitespace().skip(1) {
            words.push(u32::from_str_radix(tok, 16).unwrap());
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    words
}

#[test]
fn every_stencil_matches_clang_assembly() {
    let t = generate();
    // The SVE loads and stores of `ops_vec` need the extension enabled.
    let mut text = String::from(".text\n.arch_extension sve\n");
    let mut expect = Vec::new();
    for s in &t.stencils {
        for (w, line) in s.words.iter().zip(&s.text) {
            text.push_str(line);
            text.push('\n');
            expect.push(*w);
        }
    }
    let got = clang_words(&text, "enc");
    eprintln!("{} stencils, {} instructions checked against clang", t.stencils.len(), got.len());
    assert_eq!(got.len(), expect.len());
    let mut bad = 0;
    let mut i = 0;
    for s in &t.stencils {
        for line in &s.text {
            if got[i] != expect[i] {
                bad += 1;
                eprintln!("MISMATCH `{line}`: ours {:08x} clang {:08x}", expect[i], got[i]);
            }
            i += 1;
        }
    }
    assert_eq!(bad, 0);

    // Every stencil marked `CAN_PATCH_RD` (`info1` bit 29) must write `w0` or `x0` as its sole destination operand
    // (never `str`, `cmp`, `movk`, `ccmp`, etc.), guaranteeing `words[nw - 2] | rd` redirects the result cleanly.
    let (blob, _) = serialize(&t);
    let info_off = blob[table::H_INFO] as usize;
    let mut patchable = 0usize;
    for (i, s) in t.stencils.iter().enumerate() {
        let info1 = blob[info_off + 2 * i + 1];
        if ((info1 >> 29) & 1) != 0 {
            let line = &s.text[s.words.len() - 2];
            let mut parts = line.split_whitespace();
            let mn = parts.next().unwrap_or("");
            let dst = parts.next().unwrap_or("");
            assert!(
                matches!(dst, "w0," | "x0,") && !matches!(mn, "str" | "strb" | "strh" | "movk" | "bfm" | "bfi" | "bfxil" | "cmp" | "ccmp" | "ccmn"),
                "CAN_PATCH_RD set on non-pure-r0-dest instruction `{line}` (stencil {i})"
            );
            assert_eq!(s.words[s.words.len() - 2] & 31, 0, "CAN_PATCH_RD word Rd != 0 for `{line}`");
            patchable += 1;
        }
    }
    assert!(patchable >= 150, "expected >= 150 CAN_PATCH_RD stencils, got {patchable}");
}

#[test]
fn table_is_sane() {
    let t = generate();
    let (blob, meta) = serialize(&t);
    assert!(meta.n_stencils > 100 && meta.n_stencils < 4000, "{}", meta.n_stencils);
    assert_eq!(blob.len(), meta.total_words);
    for (&code, name) in [(&OP_ADD, "add"), (&OP_CALL, "call"), (&OP_PROLOGUE, "prologue")] {
        assert!(t.max_words[code as usize] > 0, "{name}");
    }
    let max_op_words = (t.max_words.iter().copied().max().unwrap() as u32 + 1).max(20);
    assert!(
        crate::ir::SHORT_BR_OPS * max_op_words < (1 << 18),
        "SHORT_BR_OPS={} * max_op_words={} must stay strictly below +-1 MiB K_B19 limit (262144 words)",
        crate::ir::SHORT_BR_OPS,
        max_op_words
    );
}
