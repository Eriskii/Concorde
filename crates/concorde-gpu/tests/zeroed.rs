//! `alloc_zeroed` relies on Metal zero-filling new buffers instead of a CPU memset. Kernels read counters and flags
//! from such buffers, and a garbage count is how an unbounded kernel loop starts, so check it, including after many
//! frees that would let the driver recycle memory. No kernel runs here.

use concorde_gpu::MetalContext;

#[test]
fn new_buffers_read_as_zero_even_after_recycling() {
    let ctx = MetalContext::empty().unwrap();
    let sizes = [1usize, 3, 16, 255, 4096, 65_537, 1 << 20, 3 << 20];
    for round in 0..8 {
        for &n in &sizes {
            let mut dirty = ctx.alloc_buffer::<u32>(n).unwrap();
            dirty.as_mut_slice().fill(0xDEAD_BEEF ^ round);
            drop(dirty);
            let fresh = ctx.alloc_zeroed::<u32>(n).unwrap();
            assert!(fresh.as_slice().iter().all(|&w| w == 0), "round {round}: {n}-element buffer was not zeroed");
        }
    }
}
