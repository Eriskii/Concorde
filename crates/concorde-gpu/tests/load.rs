mod common;
use std::path::PathBuf;

use common::*;

fn dir(name: &str) -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("load-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn load_files_concatenates_in_order_with_offsets() {
    let ctx = ctx();
    let dir = dir("order");
    let mut rng = Rng(11);
    // Empty, tiny, page-ish, and a file bigger than the loader's 4 MiB piece size (split across threads).
    let sizes = [0usize, 1, 7, 16383, 16384, 16385, 5_000_003, 0, 123, 1 << 20];
    let mut contents = Vec::new();
    let mut paths = Vec::new();
    for (i, &size) in sizes.iter().enumerate() {
        let data: Vec<u8> = (0..size).map(|_| rng.next_u32() as u8).collect();
        let p = dir.join(format!("f{i}.rs"));
        std::fs::write(&p, &data).unwrap();
        contents.push(data);
        paths.push(p);
    }
    for threads in [0usize, 1, 3, 8, 64] {
        let loaded = ctx.load_files(&paths, threads).unwrap();
        let mut at = 0u32;
        assert_eq!(loaded.file_start.len(), sizes.len() + 1);
        for (i, data) in contents.iter().enumerate() {
            assert_eq!(loaded.file_start[i], at, "threads={threads} file {i}");
            assert_eq!(&loaded.bytes.as_slice()[at as usize..at as usize + data.len()], &data[..], "file {i}");
            at += data.len() as u32;
        }
        assert_eq!(loaded.file_start[sizes.len()], at);
        assert_eq!(loaded.bytes.len(), at as usize);
    }
    let empty: [PathBuf; 0] = [];
    let none = ctx.load_files(&empty, 4).unwrap();
    assert_eq!((none.bytes.len(), none.file_start.as_slice()), (0, &[0u32][..]));
    let mut with_missing = paths.clone();
    with_missing.push(dir.join("missing.rs"));
    let err = ctx.load_files(&with_missing, 4).err().expect("missing file must fail");
    assert!(err.contains("missing.rs"), "{err}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn loaded_bytes_are_readable_by_the_gpu() {
    let ctx = ctx();
    let dir = dir("gpu");
    let paths: Vec<PathBuf> = (0..5)
        .map(|i| {
            let p = dir.join(format!("g{i}.txt"));
            std::fs::write(&p, vec![i as u8 + 1; 4000 + i * 4]).unwrap(); // multiples of 4 bytes
            p
        })
        .collect();
    let loaded = ctx.load_files(&paths, 4).unwrap();
    let words = loaded.bytes.reinterpret::<u32>();
    let sum = ctx.alloc_zeroed::<u32>(1).unwrap();
    run(&ctx, |b| {
        concorde_gpu::reduce::encode_reduce_u32(&ctx, b, concorde_gpu::reduce::ReduceOp::Max, &words, &sum, words.len())
    });
    assert_eq!(sum.as_slice()[0], 0x0505_0505);
    std::fs::remove_dir_all(&dir).unwrap();
}
