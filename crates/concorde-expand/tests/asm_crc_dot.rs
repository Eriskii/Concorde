//! AArch64 `crc32{,c}{b,h,w,x}` and vector `udot`/`sdot` words independently verified against Clang.
use concorde_expand::builtins::asm::assemble_line;

#[test]
fn crc_and_dot_register_fields() {
    for (src, word) in [
        ("crc32b w3, w4, w5", 0x1ac5_4083),
        ("crc32h w3, w4, w5", 0x1ac5_4483),
        ("crc32w w3, w4, w5", 0x1ac5_4883),
        ("CRC32X W3, W4, X5", 0x9ac5_4c83),
        ("crc32cb w3, w4, w5", 0x1ac5_5083),
        ("crc32ch w3, w4, w5", 0x1ac5_5483),
        ("crc32cw w3, w4, w5", 0x1ac5_5883),
        ("crc32cx w3, w4, x5", 0x9ac5_5c83),
        ("udot v3.4s, v4.16b, v5.16b", 0x6e85_9483),
        ("udot v3.2s, v4.8b, v5.8b", 0x2e85_9483),
        ("sdot v3.4s, v4.16b, v5.16b", 0x4e85_9483),
        ("sdot v3.2s, v4.8b, v5.8b", 0x0e85_9483),
    ] {
        assert_eq!(assemble_line(src).unwrap(), word, "{src}");
    }
}

#[test]
fn crc_and_dot_reject_invalid_operands() {
    for src in [
        "crc32x w3, w4, w5",
        "crc32cx x3, w4, x5",
        "crc32cw w3, x4, w5",
        "crc32b w3, w4, x5",
        "crc32b w3, w4",
        "udot v3.2s, v4.16b, v5.16b",
        "sdot v3.4s, v4.16b, v5.8b",
    ] {
        assert!(assemble_line(src).is_err(), "{src}");
    }
}
