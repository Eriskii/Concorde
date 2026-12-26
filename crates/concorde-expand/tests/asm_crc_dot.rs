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

#[test]
fn portable_atomic_aarch64_encodings() {
    // Every word independently verified against Apple clang (-march=armv9.4-a+lse+lse128+rcpc3) + objdump -d.
    for (src, word) in [
        // ldp / stp
        ("ldp x0, x1, [x2]", 0xa940_0440),
        ("ldp x6, x7, [x0, #16]", 0xa941_1c06),
        ("ldp x6, x7, [sp, #-16]", 0xa97f_1fe6),
        ("ldp w0, w1, [x2, #8]", 0x2941_0440),
        ("stp x0, x1, [x2]", 0xa900_0440),
        ("stp x6, x7, [x0, #16]", 0xa901_1c06),
        ("stp x6, x7, [sp, #-16]", 0xa93f_1fe6),
        ("stp w0, w1, [x2, #-8]", 0x293f_0440),
        // FEAT_LRCPC3 ldiapp / stilp
        ("ldiapp x0, x1, [x0]", 0xd941_1800),
        ("ldiapp x3, x4, [x5]", 0xd944_18a3),
        ("ldiapp w3, w4, [x5]", 0x9944_18a3),
        ("stilp x0, x1, [x2]", 0xd901_1840),
        ("stilp x3, x4, [sp]", 0xd904_1be3),
        ("stilp w3, w4, [x5]", 0x9904_18a3),
        // ldar / stlr
        ("ldar x0, [x1]", 0xc8df_fc20),
        ("ldar w0, [x1]", 0x88df_fc20),
        ("ldarb w0, [x1]", 0x08df_fc20),
        ("ldarh w0, [x1]", 0x48df_fc20),
        ("stlr x0, [x1]", 0xc89f_fc20),
        ("stlr w0, [x1]", 0x889f_fc20),
        ("stlrb w0, [x1]", 0x089f_fc20),
        ("stlrh w0, [x1]", 0x489f_fc20),
        // ldxp / ldaxp / stxp / stlxp
        ("ldxp x0, x1, [x2]", 0xc87f_0440),
        ("ldaxp x0, x1, [x2]", 0xc87f_8440),
        ("ldaxp xzr, x3, [x2]", 0xc87f_8c5f),
        ("ldxp w0, w1, [x2]", 0x887f_0440),
        ("ldaxp w0, w1, [x2]", 0x887f_8440),
        ("stxp w3, x0, x1, [x2]", 0xc823_0440),
        ("stlxp w3, x0, x1, [x2]", 0xc823_8440),
        ("stxp w3, w0, w1, [x2]", 0x8823_0440),
        ("stlxp w3, w0, w1, [x2]", 0x8823_8440),
        // ldxr / ldaxr / stxr / stlxr
        ("ldxr x0, [x2]", 0xc85f_7c40),
        ("ldaxr x0, [x2]", 0xc85f_fc40),
        ("ldxrb w0, [x2]", 0x085f_7c40),
        ("ldaxrb w0, [x2]", 0x085f_fc40),
        ("ldxrh w0, [x2]", 0x485f_7c40),
        ("ldaxrh w0, [x2]", 0x485f_fc40),
        ("stxr w3, x0, [x2]", 0xc803_7c40),
        ("stlxr w3, x0, [x2]", 0xc803_fc40),
        ("stxrb w3, w0, [x2]", 0x0803_7c40),
        ("stlxrb w3, w0, [x2]", 0x0803_fc40),
        ("stxrh w3, w0, [x2]", 0x4803_7c40),
        ("stlxrh w3, w0, [x2]", 0x4803_fc40),
        // FEAT_LSE casp / cas
        ("casp x2, x3, x4, x5, [x0]", 0x4822_7c04),
        ("caspa x2, x3, x4, x5, [x0]", 0x4862_7c04),
        ("caspl x2, x3, x4, x5, [x0]", 0x4822_fc04),
        ("caspal x6, x7, x4, x5, [x0]", 0x4866_fc04),
        ("casp w2, w3, w4, w5, [x0]", 0x0822_7c04),
        ("caspal w2, w3, w4, w5, [x0]", 0x0862_fc04),
        ("cas x2, x4, [x0]", 0xc8a2_7c04),
        ("casa x2, x4, [x0]", 0xc8e2_7c04),
        ("casl x2, x4, [x0]", 0xc8a2_fc04),
        ("casal x2, x4, [x0]", 0xc8e2_fc04),
        ("cas w2, w4, [x0]", 0x88a2_7c04),
        ("casal w2, w4, [x0]", 0x88e2_fc04),
        ("casb w2, w4, [x0]", 0x08a2_7c04),
        ("casalb w2, w4, [x0]", 0x08e2_fc04),
        ("cash w2, w4, [x0]", 0x48a2_7c04),
        ("casalh w2, w4, [x0]", 0x48e2_fc04),
        // FEAT_LSE128 ldclrp / ldsetp / swpp
        ("ldclrp x8, x1, [x0]", 0x1921_1008),
        ("ldclrpa x8, x1, [x0]", 0x19a1_1008),
        ("ldclrpl x8, x1, [x0]", 0x1961_1008),
        ("ldclrpal x8, x1, [x0]", 0x19e1_1008),
        ("ldsetp x2, x1, [x0]", 0x1921_3002),
        ("ldsetpa x2, x1, [x0]", 0x19a1_3002),
        ("ldsetpl x2, x1, [x0]", 0x1961_3002),
        ("ldsetpal x2, x1, [x0]", 0x19e1_3002),
        ("swpp x2, x1, [x0]", 0x1921_8002),
        ("swppa x2, x1, [x0]", 0x19a1_8002),
        ("swppl x2, x1, [x0]", 0x1961_8002),
        ("swppal x2, x1, [x0]", 0x19e1_8002),
        // adc / adcs / sbc / sbcs / neg / negs / ngc / ngcs
        ("adc x0, x1, x2", 0x9a02_0020),
        ("adcs x0, x1, x2", 0xba02_0020),
        ("adc w0, w1, w2", 0x1a02_0020),
        ("adcs w0, w1, w2", 0x3a02_0020),
        ("sbc x0, x1, x2", 0xda02_0020),
        ("sbcs x0, x1, x2", 0xfa02_0020),
        ("sbcs xzr, x1, x2", 0xfa02_003f),
        ("sbc w0, w1, w2", 0x5a02_0020),
        ("sbcs w0, w1, w2", 0x7a02_0020),
        ("neg x0, x1", 0xcb01_03e0),
        ("negs x0, x1", 0xeb01_03e0),
        ("neg w0, w1", 0x4b01_03e0),
        ("negs w0, w1", 0x6b01_03e0),
        ("ngc x0, x1", 0xda01_03e0),
        ("ngcs x0, x1", 0xfa01_03e0),
        ("ngc w0, w1", 0x5a01_03e0),
        ("ngcs w0, w1", 0x7a01_03e0),
        // ccmp / ccmn
        ("ccmp x0, x1, #0, eq", 0xfa41_0000),
        ("ccmp x0, x1, #4, ne", 0xfa41_1004),
        ("ccmp w0, w1, #15, lo", 0x7a41_300f),
        ("ccmp x0, #5, #0, eq", 0xfa45_0800),
        ("ccmp w0, #31, #8, hi", 0x7a5f_8808),
        ("ccmn x0, x1, #0, eq", 0xba41_0000),
        ("ccmn w0, #7, #3, ge", 0x3a47_a803),
        // ID_AA64* sysregs
        ("mrs x0, ID_AA64ISAR0_EL1", 0xd538_0600),
        ("mrs x0, ID_AA64ISAR1_EL1", 0xd538_0620),
        ("mrs x0, ID_AA64ISAR3_EL1", 0xd538_0660),
        ("mrs x0, ID_AA64MMFR2_EL1", 0xd538_0740),
    ] {
        assert_eq!(assemble_line(src).unwrap(), word, "{src}");
    }
    for bad in [
        "casp x1, x2, x4, x5, [x0]",
        "casp x2, x4, x4, x5, [x0]",
        "stxp x3, x0, x1, [x2]",
        "ccmp x0, x1, #16, eq",
        "ccmp x0, #32, #0, eq",
        "ldp x0, x1, [x2, #4]",
        "ldp x0, x1, [x2, #512]",
    ] {
        assert!(assemble_line(bad).is_err(), "{bad}");
    }
}
