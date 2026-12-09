//! Chunking of the source: how many slots (chunks) each file gets. The GPU decides where each chunk starts.

/// Target chunk size in bytes. A file of `len` bytes gets `max(1, ceil(len / K))` slots; a slot after the first
/// starts just after the last newline of its `K`-byte window.
pub const CHUNK_BYTES: u32 = 256;

/// Prefix sums of slots per file: `slot_lo[f]..slot_lo[f + 1]` are the slots of file `f`.
pub fn slot_table(file_start: &[u32], chunk_bytes: u32) -> Vec<u32> {
    let mut lo = Vec::with_capacity(file_start.len());
    let mut acc = 0u32;
    for w in file_start.windows(2) {
        lo.push(acc);
        acc += (w[1] - w[0]).div_ceil(chunk_bytes).max(1);
    }
    lo.push(acc);
    lo
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slots_per_file() {
        let t = slot_table(&[0, 0, 1, 2049, 2049 + 4096], 2048);
        assert_eq!(t, vec![0, 1, 2, 3, 5]);
    }
}
