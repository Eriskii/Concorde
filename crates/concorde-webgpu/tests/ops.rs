mod common;

use common::*;
use concorde_webgpu::compact::*;
use concorde_webgpu::ops::*;

#[test]
fn fill_iota_copy_gather_scatter_match_cpu() {
    let ctx = ctx();
    for &mode in MODES {
        for &n in BOUNDARY_SIZES {
            let cap = capacity(mode, n);
            let mut rng = Rng(n as u64 + 7);
            let src_data: Vec<u32> = (0..cap).map(|_| rng.next_u32()).collect();
            let indices_data: Vec<u32> =
                (0..cap).map(|i| if cap == 0 { 0 } else { (i as u32).wrapping_mul(7) % cap as u32 }).collect();

            // fill + iota into one batch, read back
            let fill = ctx.upload_slice(&vec![0xDEAD_BEEFu32; cap]).unwrap();
            let iota = ctx.upload_slice(&vec![0xDEAD_BEEFu32; cap]).unwrap();
            run_with_len(&ctx, mode, n, |b, len| {
                encode_fill_u32(&ctx, b, &fill, len, 0x1234_5678)?;
                encode_iota_u32(&ctx, b, &iota, len, 100)?;
                Ok(())
            });
            let got_fill = fill.read(&ctx).unwrap();
            let got_iota = iota.read(&ctx).unwrap();
            for i in 0..cap {
                if i < n {
                    assert_eq!(got_fill[i], 0x1234_5678, "{mode:?} n={n} fill i={i}");
                    assert_eq!(got_iota[i], 100u32.wrapping_add(i as u32), "{mode:?} n={n} iota i={i}");
                } else {
                    assert_eq!(got_fill[i], 0xDEAD_BEEF, "{mode:?} n={n} fill past n i={i}");
                    assert_eq!(got_iota[i], 0xDEAD_BEEF, "{mode:?} n={n} iota past n i={i}");
                }
            }

            // copy src -> dst (and same-buffer no-op)
            let src = ctx.upload_slice(&src_data).unwrap();
            let dst = ctx.upload_slice(&vec![0u32; cap]).unwrap();
            run_with_len(&ctx, mode, n, |b, len| {
                encode_copy_u32(&ctx, b, &src, &dst, len)?;
                encode_copy_u32(&ctx, b, &src, &src, len)?;
                Ok(())
            });
            let got_dst = dst.read(&ctx).unwrap();
            let got_src = src.read(&ctx).unwrap();
            assert_eq!(&got_dst[..n], &src_data[..n], "{mode:?} n={n} copy");
            assert_eq!(got_src, src_data, "{mode:?} n={n} self-copy changed src");
            assert!(got_dst[n..].iter().all(|&v| v == 0), "{mode:?} n={n} copy past n");

            // gather
            let indices = ctx.upload_slice(&indices_data).unwrap();
            let gathered = ctx.upload_slice(&vec![0u32; cap]).unwrap();
            run_with_len(&ctx, mode, n, |b, len| encode_gather_u32(&ctx, b, &src, &indices, &gathered, len));
            let got_gather = gathered.read(&ctx).unwrap();
            for i in 0..n {
                assert_eq!(got_gather[i], src_data[indices_data[i] as usize], "{mode:?} n={n} gather i={i}");
            }
            assert!(got_gather[n..].iter().all(|&v| v == 0), "{mode:?} n={n} gather past n");

            // scatter: use a permutation for n items
            let perm: Vec<u32> = (0..cap as u32).rev().collect();
            let perm_buf = ctx.upload_slice(&perm).unwrap();
            let scattered = ctx.upload_slice(&vec![0u32; cap]).unwrap();
            run_with_len(&ctx, mode, n, |b, len| encode_scatter_u32(&ctx, b, &src, &perm_buf, &scattered, len));
            let got_scatter = scattered.read(&ctx).unwrap();
            for i in 0..n {
                assert_eq!(got_scatter[perm[i] as usize], src_data[i], "{mode:?} n={n} scatter i={i}");
            }
            for i in n..cap {
                assert_eq!(got_scatter[perm[i] as usize], 0, "{mode:?} n={n} scatter past n i={i}");
            }
        }
    }
}

#[test]
fn copy_u64_round_trips_all_bits() {
    let ctx = ctx();
    for &n in &[0usize, 1, 7, 255, 256, 257, 1025] {
        let mut rng = Rng(n as u64 + 3);
        let data: Vec<u64> = (0..n).map(|_| rng.next_u64()).collect();
        let src = ctx.upload_slice(&data).unwrap();
        let dst = ctx.upload_slice(&vec![0xDEAD_BEEF_CAFE_F00Du64; n]).unwrap();
        run(&ctx, |b| encode_copy_u64(&ctx, b, &src, &dst, n));
        assert_eq!(dst.read(&ctx).unwrap(), data, "n={n}");
    }
}

#[test]
fn compact_offsets_indices_and_select() {
    let ctx = ctx();
    for &mode in MODES {
        for &n in BOUNDARY_SIZES {
            let cap = capacity(mode, n);
            let mut rng = Rng(n as u64 + 11);
            let flags_data: Vec<u32> = (0..cap).map(|_| if rng.below(3) == 0 { 1 } else { 0 }).collect();
            let src_data: Vec<u32> = (0..cap).map(|i| (i as u32).wrapping_mul(13) + 1).collect();
            let flags = ctx.upload_slice(&flags_data).unwrap();
            let offsets = ctx.upload_slice(&vec![0u32; cap]).unwrap();
            let count = ctx.alloc_zeroed::<u32>(1).unwrap();
            let src = ctx.upload_slice(&src_data).unwrap();
            let selected_idx = ctx.upload_slice(&vec![0xFFFF_FFFFu32; cap]).unwrap();
            let selected = ctx.upload_slice(&vec![0xFFFF_FFFFu32; cap]).unwrap();
            let count2 = ctx.alloc_zeroed::<u32>(1).unwrap();
            run_with_len(&ctx, mode, n, |b, len| {
                encode_compact_offsets(&ctx, b, &flags, &offsets, &count, len)?;
                encode_compact_indices(&ctx, b, &flags, &offsets, &selected_idx, len)?;
                encode_select_u32(&ctx, b, &flags, &src, &selected, &count2, len)?;
                Ok(())
            });

            let mut acc = 0u32;
            let mut expected_indices = Vec::new();
            let got_offsets = offsets.read(&ctx).unwrap();
            for i in 0..n {
                if flags_data[i] != 0 {
                    expected_indices.push(i as u32);
                }
                assert_eq!(got_offsets[i], acc, "{mode:?} n={n} offset i={i}");
                if flags_data[i] != 0 {
                    acc += 1;
                }
            }
            let kept = count.read(&ctx).unwrap()[0];
            assert_eq!(kept, acc, "{mode:?} n={n} count");
            assert_eq!(count2.read(&ctx).unwrap()[0], acc, "{mode:?} n={n} count2");
            let got_idx = selected_idx.read(&ctx).unwrap();
            assert_eq!(&got_idx[..acc as usize], &expected_indices[..], "{mode:?} n={n} indices");
            assert!(got_idx[acc as usize..].iter().all(|&v| v == 0xFFFF_FFFF), "{mode:?} n={n} indices past count");
            let got_sel = selected.read(&ctx).unwrap();
            for (k, &i) in expected_indices.iter().enumerate() {
                assert_eq!(got_sel[k], src_data[i as usize], "{mode:?} n={n} select k={k}");
            }
            assert!(got_sel[acc as usize..].iter().all(|&v| v == 0xFFFF_FFFF), "{mode:?} n={n} select past count");
        }
    }
}

#[test]
fn all_kernels_compile() {
    let ctx = ctx();
    ctx.prewarm_all().expect("all WGSL kernels compile");
}
