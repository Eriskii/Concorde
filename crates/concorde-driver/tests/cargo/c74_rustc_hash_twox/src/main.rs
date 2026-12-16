use foldhash::fast::FixedState;
use rustc_hash::FxHashMap;
use std::hash::{BuildHasher, Hash, Hasher};
use twox_hash::{XxHash3_64, XxHash3_128, XxHash32, XxHash64};

fn main() {
    let mut fx: FxHashMap<&str, u64> = FxHashMap::default();
    for (i, k) in ["alpha", "beta", "gamma", "delta", "epsilon"].iter().enumerate() {
        fx.insert(*k, (i as u64 + 1) * 17);
    }
    let fx_sum: u64 = fx.values().sum();
    let msg = b"The quick brown fox jumps over the lazy dog";
    let h32 = XxHash32::oneshot(0x1234_5678, msg);
    let h64 = XxHash64::oneshot(0x1234_5678, msg);
    let h3_64 = XxHash3_64::oneshot(msg);
    let h3_128 = XxHash3_128::oneshot(msg);

    let fh = FixedState::with_seed(42);
    let mut hasher = fh.build_hasher();
    msg.hash(&mut hasher);
    let fh_val = hasher.finish();

    println!("fx_sum={fx_sum} xx32={h32:#010x} xx64={h64:#018x} xx3_64={h3_64:#018x} xx3_128={h3_128:#034x} fold={fh_val:#018x}");
}
