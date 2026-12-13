// A borrow passes its expected type to its operand, and a const's or static's initializer has the declared type
// (TYPES.md rule 420): in `&[(1, &[7, 8, 9]), (2, &[5])]` against `&[(u64, &[u8])]` the first tuple's `&[7, 8, 9]` was
// checked without an expected type, a `&[i32; 3]` (its elements `i32`), so its value had the length 1 and the elements
// of the wrong width; a `&[u8]` before a `u8` read a pointer as the length. libc's build script has
// `const CHECK_CFG_EXTRA: &[(&str, &[&str])]` and joins the inner slices.
static E2: [(u8, &[u8]); 2] = [(1, &[7, 8, 9]), (2, &[5])];
static E3: [(&[u8], u8); 2] = [(&[7, 8, 9], 1), (&[5], 2)];
static E4: &[(u64, &[u8])] = &[(1, &[7, 8, 9]), (2, &[5])];
static E5: &[((), &[u8])] = &[((), &[7, 8, 9]), ((), &[5])];
static E6: &[[&[u8]; 1]] = &[[&[7, 8, 9]], [&[5]]];
static E7: &[(&[u8], u8)] = &[(&[7, 8, 9], 1), (&[5], 2)];
const CHECK_CFG_EXTRA: &[(&str, &[&str])] = &[
    ("target_os", &["switch", "aix", "ohos", "hurd", "rtems", "visionos", "nuttx", "cygwin", "qurt", "vxworks", "wasi"]),
    ("target_env", &["illumos", "wasi", "aix", "ohos", "nto71_iosource", "nto80"]),
    ("target_arch", &["loongarch64", "mips32r6", "mips64r6", "csky"]),
];

fn lens(s: &[(u8, &[u8])]) -> Vec<(u8, usize, u32)> {
    s.iter().map(|x| (x.0, x.1.len(), x.1.iter().map(|&b| b as u32).sum())).collect()
}

fn main() {
    println!("{:?}", lens(&E2));
    println!("{:?}", E3.iter().map(|x| (x.1, x.0.to_vec())).collect::<Vec<_>>());
    println!("{:?}", E4.iter().map(|x| (x.0, x.1.to_vec())).collect::<Vec<_>>());
    println!("{:?}", E5.iter().map(|x| x.1.to_vec()).collect::<Vec<_>>());
    println!("{:?}", E6.iter().map(|x| x[0].to_vec()).collect::<Vec<_>>());
    println!("{:?}", E7.iter().map(|x| (x.0.to_vec(), x.1)).collect::<Vec<_>>());
    let local: &[(u8, &[u8])] = &[(1, &[7, 8, 9]), (2, &[5])];
    println!("{:?}", lens(local));
    let nested: &[(u8, (u16, &[u16]))] = &[(1, (2, &[300, 400])), (3, (4, &[500]))];
    println!("{:?}", nested.iter().map(|x| (x.0, (x.1).0, (x.1).1.to_vec())).collect::<Vec<_>>());
    for (name, values) in CHECK_CFG_EXTRA {
        let values = values.join("\",\"");
        println!("cargo:rustc-check-cfg=cfg({name},values(\"{values}\"))");
    }
}
