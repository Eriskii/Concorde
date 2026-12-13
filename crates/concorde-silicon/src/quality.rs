//! How well a hash spreads a set of distinct keys: full collisions in the bits a table keeps, and the probe lengths of
//! an open-addressing table like the lexer's (linear probing, at most half full) and like hashbrown's (groups of 16
//! from the low bits, a 7-bit tag from the top bits).

/// What `measure` found for one hash over one key set.
#[derive(Clone, Debug)]
pub struct Quality {
    pub keys: usize,
    /// Pairs of keys with equal low 32 bits, and what a random function would give (`n^2 / 2^33`).
    pub collisions32: u64,
    pub expected32: f64,
    /// Pairs with equal 64-bit hashes (0 for a good 64-bit hash; a 32-bit hash duplicated counts its collisions).
    pub collisions64: u64,
    /// Linear probing over `2^k >= 2n` slots by the low bits: mean and longest probe of a successful lookup, and the
    /// mean a random function gives at that load.
    pub probe_mean: f64,
    pub probe_max: u32,
    pub probe_ideal: f64,
    /// Hashbrown's layout at its maximum load (7/8): keys whose group (low bits) holds another key with the same
    /// 7-bit tag (top bits), per key; random gives about 0.1.
    pub tag_false: f64,
}

/// Measures `hashes` (one per distinct key).
pub fn measure(hashes: &[u64]) -> Quality {
    let n = hashes.len();
    let mut lo: Vec<u32> = hashes.iter().map(|&h| h as u32).collect();
    lo.sort_unstable();
    let collisions32 = runs(&lo);
    let mut all = hashes.to_vec();
    all.sort_unstable();
    let collisions64 = runs(&all);

    let slots = (2 * n).next_power_of_two().max(16);
    let mask = slots - 1;
    let mut table = vec![false; slots];
    let (mut sum, mut max) = (0u64, 0u32);
    for &h in hashes {
        let mut i = h as usize & mask;
        let mut p = 1u32;
        while table[i] {
            i = (i + 1) & mask;
            p += 1;
        }
        table[i] = true;
        sum += p as u64;
        max = max.max(p);
    }
    let load = n as f64 / slots as f64;

    // Hashbrown: buckets = next power of two of n * 8 / 7; a lookup scans the 16 control bytes at its position.
    let buckets = ((n * 8).div_ceil(7)).next_power_of_two().max(16);
    let bmask = buckets - 1;
    let mut groups: Vec<Vec<u8>> = vec![Vec::new(); buckets / 16];
    for &h in hashes {
        groups[(h as usize & bmask) / 16].push((h >> 57) as u8);
    }
    let mut false_tags = 0u64;
    for g in &groups {
        let mut t = g.clone();
        t.sort_unstable();
        false_tags += runs_keys(&t);
    }

    Quality {
        keys: n,
        collisions32,
        expected32: (n as f64) * (n as f64 - 1.0) / 2.0 / 4_294_967_296.0,
        collisions64,
        probe_mean: sum as f64 / n.max(1) as f64,
        probe_max: max,
        probe_ideal: 0.5 * (1.0 + 1.0 / (1.0 - load)),
        tag_false: false_tags as f64 / n.max(1) as f64,
    }
}

/// Pairs of equal neighbours in a sorted slice: `sum over runs of r * (r - 1) / 2`.
fn runs<T: PartialEq + Copy>(s: &[T]) -> u64 {
    let mut pairs = 0u64;
    let mut i = 0;
    while i < s.len() {
        let mut j = i + 1;
        while j < s.len() && s[j] == s[i] {
            j += 1;
        }
        let r = (j - i) as u64;
        pairs += r * (r - 1) / 2;
        i = j;
    }
    pairs
}

/// Keys that share their tag with another key of the group (each such key counted once).
fn runs_keys(s: &[u8]) -> u64 {
    let mut keys = 0u64;
    let mut i = 0;
    while i < s.len() {
        let mut j = i + 1;
        while j < s.len() && s[j] == s[i] {
            j += 1;
        }
        if j - i > 1 {
            keys += (j - i) as u64;
        }
        i = j;
    }
    keys
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_pairs() {
        assert_eq!(runs(&[1, 1, 1, 2, 3, 3]), 4);
        let q = measure(&[1, 2, 3, 1 << 40 | 1]);
        assert_eq!(q.collisions32, 1);
        assert_eq!(q.collisions64, 0);
    }
}
