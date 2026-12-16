use fixedbitset::FixedBitSet;
use slotmap::{SecondaryMap, SlotMap, new_key_type};

new_key_type! {
    struct NodeKey;
}

fn main() {
    let mut sm: SlotMap<NodeKey, String> = SlotMap::with_key();
    let mut weights: SecondaryMap<NodeKey, i32> = SecondaryMap::new();
    let k1 = sm.insert("alpha".to_string());
    let k2 = sm.insert("beta".to_string());
    let k3 = sm.insert("gamma".to_string());
    weights.insert(k1, 10);
    weights.insert(k2, 20);
    weights.insert(k3, 30);

    let removed = sm.remove(k2);
    let k4 = sm.insert("delta".to_string());
    weights.insert(k4, 40);
    println!("removed={removed:?} stale={:?} len={}", sm.get(k2), sm.len());
    let mut entries: Vec<_> = sm.iter().map(|(k, v)| (v.as_str(), weights[k])).collect();
    entries.sort();
    println!("entries={entries:?}");

    let mut bs1 = FixedBitSet::with_capacity(64);
    let mut bs2 = FixedBitSet::with_capacity(64);
    for i in [1, 3, 5, 17, 31, 63] {
        bs1.insert(i);
    }
    for i in [3, 5, 8, 17, 42] {
        bs2.insert(i);
    }
    let inter: Vec<usize> = bs1.intersection(&bs2).collect();
    let union_cnt = bs1.union(&bs2).count();
    let diff: Vec<usize> = bs1.difference(&bs2).collect();
    println!("inter={inter:?} union_cnt={union_cnt} diff={diff:?} ones={}", bs1.count_ones(..));
}
