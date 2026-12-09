mod common;
use std::path::PathBuf;

use common::*;
use concorde_gpu::mapped::OutputFile;
use concorde_gpu::ops::*;
use concorde_gpu::reduce::{ReduceOp, encode_reduce_u32};

fn tmp(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(format!("mapped-{}-{name}", std::process::id()))
}

fn page() -> usize {
    16384
}

fn words(n: usize, seed: u64) -> Vec<u32> {
    let mut rng = Rng(seed);
    (0..n).map(|_| rng.next_u32()).collect()
}

fn as_bytes(w: &[u32]) -> Vec<u8> {
    w.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[test]
fn mapped_input_is_read_by_the_gpu_without_a_copy() {
    let ctx = ctx();
    // Sizes below, at and above a page; not a multiple of the page size, and an exact multiple.
    for n_words in [1usize, 1000, page() / 4 - 1, page() / 4, page() / 4 + 1, 100_003, 3 * page() / 4] {
        let data = words(n_words, n_words as u64);
        let path = tmp(&format!("in-{n_words}"));
        std::fs::write(&path, as_bytes(&data)).unwrap();
        let buf = ctx.map_file(&path).unwrap();
        assert_eq!(buf.len(), n_words * 4);
        assert_eq!(buf.as_slice(), &as_bytes(&data)[..], "CPU view of the mapping");
        let view = buf.reinterpret::<u32>();
        assert_eq!(view.len(), n_words);
        let (sum, copy) = (ctx.alloc_zeroed::<u32>(1).unwrap(), ctx.alloc_zeroed::<u32>(n_words).unwrap());
        run(&ctx, |b| {
            encode_reduce_u32(&ctx, b, ReduceOp::Sum, &view, &sum, n_words)?;
            encode_copy_u32(&ctx, b, &view, &copy, n_words)
        });
        assert_eq!(sum.as_slice()[0], data.iter().fold(0u32, |a, &x| a.wrapping_add(x)), "n_words={n_words}");
        assert_eq!(copy.as_slice(), &data[..]);
        // The file can be deleted while mapped; the mapping stays valid until the buffers are dropped.
        std::fs::remove_file(&path).unwrap();
        assert_eq!(view.as_slice(), &data[..]);
    }
}

#[test]
fn mapped_region_and_empty_file() {
    let ctx = ctx();
    let data = words(3 * page() / 4 + 100, 5);
    let path = tmp("region");
    std::fs::write(&path, as_bytes(&data)).unwrap();
    let buf = ctx.map_file_region(&path, page() as u64, 5000).unwrap();
    assert_eq!(buf.as_slice(), &as_bytes(&data)[page()..page() + 5000]);
    assert!(ctx.map_file_region(&path, 100, 10).is_err(), "unaligned offset");
    assert!(ctx.map_file_region(&path, 0, data.len() * 4 + 1).is_err(), "region past end");
    std::fs::remove_file(&path).unwrap();
    let empty = tmp("empty");
    std::fs::write(&empty, b"").unwrap();
    assert_eq!(ctx.map_file(&empty).unwrap().len(), 0);
    assert!(ctx.map_file(&tmp("does-not-exist")).is_err());
    std::fs::remove_file(&empty).unwrap();
}

#[test]
fn gpu_writes_an_output_file_directly() {
    use std::os::unix::fs::PermissionsExt;
    let ctx = ctx();
    for (capacity, used) in [(100usize, 100usize), (page(), 4000), (3 * page() + 17, 2 * page() + 5), (1, 0)] {
        let path = tmp(&format!("out-{capacity}"));
        let out: OutputFile = ctx.create_output_file(&path, capacity).unwrap();
        assert_eq!(out.buffer().len(), capacity);
        let view = out.buffer().reinterpret::<u32>();
        let n_words = capacity / 4;
        run(&ctx, |b| encode_iota_u32(&ctx, b, &view, n_words, 7));
        out.finish(used, 0o755).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(bytes.len(), used);
        let expect = as_bytes(&(0..n_words as u32).map(|i| i + 7).collect::<Vec<_>>());
        assert_eq!(
            bytes,
            expect[..used.min(expect.len())]
                .iter()
                .copied()
                .chain(std::iter::repeat_n(0u8, used.saturating_sub(expect.len())))
                .collect::<Vec<_>>()
        );
        assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o755);
        // Round trip: map what the GPU wrote and read it back on the GPU.
        if used >= 4 {
            let back = ctx.map_file(&path).unwrap().reinterpret::<u32>();
            let sum = ctx.alloc_zeroed::<u32>(1).unwrap();
            run(&ctx, |b| encode_reduce_u32(&ctx, b, ReduceOp::Max, &back, &sum, used / 4));
            assert_eq!(sum.as_slice()[0], (used / 4 - 1) as u32 + 7);
        }
        std::fs::remove_file(&path).unwrap();
    }
}

#[test]
fn output_finish_rejects_length_beyond_capacity() {
    let ctx = ctx();
    let path = tmp("out-too-long");
    let out = ctx.create_output_file(&path, 10).unwrap();
    assert!(out.finish(11, 0o644).is_err());
    std::fs::remove_file(&path).unwrap();
}
