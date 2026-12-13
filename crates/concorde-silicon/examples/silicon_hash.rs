//! Hashing on the AES and CRC units against today's functions, on the std graph's real identifiers (docs/SILICON.md,
//! unit 1): throughput by input size, the lexer's symbol-table key over every identifier occurrence, an intern of all
//! of them into a table like the lexer's, the quality of each hash over the distinct symbols and over integer keys
//! shaped like Concorde's map keys, and `HashMap` speed with `Fx` against the CRC hasher.
//!
//! `cargo run --release -p concorde-silicon --example silicon_hash`

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::time::Instant;

use concorde_cpu::qos::Qos;
use concorde_silicon::hash::{aes, base, crc};
use concorde_silicon::quality::{Quality, measure};
use concorde_silicon::stddata;

fn best<R>(repeats: usize, mut f: impl FnMut() -> R) -> f64 {
    (0..repeats)
        .map(|_| {
            let t = Instant::now();
            std::hint::black_box(f());
            t.elapsed().as_secs_f64()
        })
        .fold(f64::INFINITY, f64::min)
}

type TextKey = fn(&[u8], usize, usize) -> u32;
const TEXT_KEYS: [(&str, TextKey); 3] = [
    ("today (3 multiplies)", base::text_key),
    ("CRC32C (2 crc32cx)", crc::text_key),
    ("AES (2 rounds)", aes::text_key),
];

/// The lexer's symbol table (`concorde-lex` `cpu/symtab.rs`) reduced to its probe: slots `hash << 32 | id + 1`,
/// keys compared by their two words and length. Returns the local id of every occurrence.
fn intern_all(src: &[u8], occ: &[(u32, u32)], key: TextKey) -> Vec<u32> {
    let mut slots = vec![0u64; 1 << 19];
    let mask = slots.len() - 1;
    let mut keys: Vec<(u64, u64, u32)> = Vec::with_capacity(1 << 17);
    let mut ids = Vec::with_capacity(occ.len());
    for &(lo, len) in occ {
        let (lo, len) = (lo as usize, len as usize);
        let h = key(src, lo, len);
        let (w0, w1) = base::key_words(src, lo, len);
        let mut i = h as usize & mask;
        let id = loop {
            let s = slots[i];
            if s == 0 {
                let id = keys.len() as u32;
                keys.push((w0, w1, len as u32));
                slots[i] = (h as u64) << 32 | (id as u64 + 1);
                break id;
            }
            if (s >> 32) as u32 == h {
                let id = (s as u32 - 1) as usize;
                let k = keys[id];
                // Texts over 16 bytes would compare their bytes too; the probe's ids come out the same either way.
                if k.0 == w0 && k.1 == w1 && k.2 == len as u32 {
                    break id as u32;
                }
            }
            i = (i + 1) & mask;
        };
        ids.push(id);
    }
    assert!(keys.len() * 2 < slots.len());
    ids
}

fn qline(name: &str, q: &Quality) {
    println!(
        "  {name:<28} coll32 {:>5} (random {:>7.1})  coll64 {:>4}  probe mean {:.3} (random {:.3}) max {:>3}  tag-shared {:.3}",
        q.collisions32, q.expected32, q.collisions64, q.probe_mean, q.probe_ideal, q.probe_max, q.tag_false
    );
}

fn hash_of<H: Hasher + Default>(f: impl Fn(&mut H)) -> u64 {
    let mut h = H::default();
    f(&mut h);
    h.finish()
}

/// Inserts every key, then looks every key up twice: ns per operation, minimum of 5.
fn map_ns<H: Hasher + Default, K: std::hash::Hash + Eq + Copy>(keys: &[K]) -> f64 {
    let s = best(5, || {
        let mut m: HashMap<K, u32, BuildHasherDefault<H>> = HashMap::default();
        for (i, &k) in keys.iter().enumerate() {
            m.insert(k, i as u32);
        }
        let mut x = 0u32;
        for _ in 0..2 {
            for k in keys {
                x = x.wrapping_add(m[k]);
            }
        }
        x
    });
    s * 1e9 / (keys.len() * 3) as f64
}

fn main() {
    Qos::UserInteractive.set_current();
    assert!(concorde_silicon::hash::usable(), "this CPU lacks a unit the probes use");
    let d = stddata::load(12).expect("load the std graph");
    println!(
        "std graph: {} files, {:.1} MB, {} tokens, {} identifier and lifetime occurrences, {} distinct symbols, {} header nodes (load {:.0} ms)",
        d.n_files,
        d.src.len() as f64 / 1e6,
        d.n_tokens,
        d.idents.len(),
        d.symbols.len(),
        d.nodes.len(),
        d.load_ms
    );
    let mut lens: Vec<u32> = d.idents.iter().map(|o| o.1).collect();
    lens.sort_unstable();
    let over16 = lens.iter().filter(|&&l| l > 16).count();
    println!(
        "  occurrence length: median {} B, p90 {} B, over 16 B {:.2}%",
        lens[lens.len() / 2],
        lens[lens.len() * 9 / 10],
        100.0 * over16 as f64 / lens.len() as f64
    );

    println!("\n1. Throughput by input size (one Super core; GB/s, 10^9 bytes; minimum of 7):");
    let big: Vec<u8> = d.src.iter().copied().cycle().take(64 << 20).collect();
    type Bulk = fn(&[u8]) -> u64;
    let bulk: [(&str, Bulk); 5] = [
        ("FNV-1a bytes (front digest)", base::fnv),
        ("Fx bytes (FxMap write)", |b| hash_of::<base::Fx>(|h| h.write(b))),
        ("loader hash_bytes", base::load_hash),
        ("CRC32C, 3 lanes", crc::crc64),
        ("AES, 8 lanes, 128-bit", |b| aes::hash128(b) as u64),
    ];
    print!("  {:<28}", "size");
    let sizes = [8usize, 16, 32, 64, 256, 4096, 1 << 20, 64 << 20];
    for s in sizes {
        print!(" {:>8}", if s >= 1 << 20 { format!("{}M", s >> 20) } else { s.to_string() });
    }
    println!();
    for (name, f) in bulk {
        print!("  {name:<28}");
        for s in sizes {
            let reps = ((256usize << 20) / s).clamp(1, 1 << 22);
            let reps = if s >= 1 << 20 { (512usize << 20) / s } else { reps.min(1 << 20) };
            let chunk = &big[..s];
            let t = best(if s >= 64 << 20 { 3 } else { 7 }, || {
                let mut x = 0u64;
                for _ in 0..reps {
                    x ^= f(std::hint::black_box(chunk));
                }
                x
            });
            print!(" {:>8.2}", (s * reps) as f64 / t / 1e9);
        }
        println!();
    }

    println!("\n2. The lexer's text key over every identifier occurrence (ns per key, one core, minimum of 9):");
    for (name, f) in TEXT_KEYS {
        let t = best(9, || {
            let mut x = 0u32;
            for &(lo, len) in &d.idents {
                x ^= f(&d.src, lo as usize, len as usize);
            }
            x
        });
        println!("  {name:<28} {:.2} ns", t * 1e9 / d.idents.len() as f64);
    }

    println!("\n3. Interning every occurrence into one table like the lexer's (ns per occurrence, minimum of 7):");
    let reference = intern_all(&d.src, &d.idents, base::text_key);
    for (name, f) in TEXT_KEYS {
        let ids = intern_all(&d.src, &d.idents, f);
        assert_eq!(ids, reference, "{name}: ids differ");
        let t = best(7, || intern_all(&d.src, &d.idents, f));
        println!("  {name:<28} {:.2} ns   (ids equal to today's: yes)", t * 1e9 / d.idents.len() as f64);
    }

    println!("\n4. Quality over the {} distinct symbols:", d.symbols.len());
    let sym = |f: &dyn Fn(&[u8], usize, usize) -> u64| -> Vec<u64> {
        d.symbols.iter().map(|&(lo, len)| f(&d.src, lo as usize, len as usize)).collect()
    };
    let dup = |h: u32| (h as u64) << 32 | h as u64;
    qline("today's text key (32-bit)", &measure(&sym(&|b, lo, len| dup(base::text_key(b, lo, len)))));
    qline("CRC32C text key (32-bit)", &measure(&sym(&|b, lo, len| dup(crc::text_key(b, lo, len)))));
    qline("AES text key (32-bit)", &measure(&sym(&|b, lo, len| dup(aes::text_key(b, lo, len)))));
    qline("loader hash_bytes", &measure(&sym(&|b, lo, len| base::load_hash(&b[lo..lo + len]))));
    qline("Fx over the bytes", &measure(&sym(&|b, lo, len| hash_of::<base::Fx>(|h| h.write(&b[lo..lo + len])))));
    qline("CRC32C 3 lanes (64-bit)", &measure(&sym(&|b, lo, len| crc::crc64(&b[lo..lo + len]))));
    qline("AES 128 (low 64)", &measure(&sym(&|b, lo, len| aes::hash128(&b[lo..lo + len]) as u64)));

    println!("\n5. Integer keys shaped like Concorde's map keys: Fx (today) against the CRC hasher");
    let n = 1usize << 20;
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let mut rnd = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let tuples: Vec<(u32, u32, u32)> =
        (0..n).map(|_| ((rnd() % 30) as u32, (rnd() % 200_000) as u32, (rnd() % 60_000) as u32)).collect();
    let mut tuples_u = tuples.clone();
    tuples_u.sort_unstable();
    tuples_u.dedup();
    let sets: [(&str, Vec<u64>); 5] = [
        ("u32 0..1M (node ids)", (0..n as u64).collect()),
        ("u32 x16 (aligned offsets)", (0..n as u64).map(|i| i * 16).collect()),
        ("u32 x128 (lines)", (0..n as u64).map(|i| i * 128).collect()),
        ("u64 x4096 (page addresses)", (0..n as u64).map(|i| (i * 4096) | 0x1_0000_0000).collect()),
        ("u64 random", (0..n).map(|_| rnd()).collect()),
    ];
    for (name, keys) in &sets {
        let k32 = name.starts_with("u32");
        let hf = |h: &mut dyn Hasher, k: u64| if k32 { h.write_u32(k as u32) } else { h.write_u64(k) };
        let fx: Vec<u64> = keys.iter().map(|&k| hash_of::<base::Fx>(|h| hf(h, k))).collect();
        let cr: Vec<u64> = keys.iter().map(|&k| hash_of::<crc::Crc>(|h| hf(h, k))).collect();
        println!("  {name}:");
        qline("Fx", &measure(&fx));
        qline("CRC", &measure(&cr));
        let (tf, tc) = if k32 {
            let k: Vec<u32> = keys.iter().map(|&k| k as u32).collect();
            (map_ns::<base::Fx, u32>(&k), map_ns::<crc::Crc, u32>(&k))
        } else {
            (map_ns::<base::Fx, u64>(keys), map_ns::<crc::Crc, u64>(keys))
        };
        println!("    HashMap insert + 2 lookups: Fx {tf:.1} ns, CRC {tc:.1} ns per operation");
    }
    let fx: Vec<u64> = tuples_u.iter().map(|t| hash_of::<base::Fx>(|h| std::hash::Hash::hash(t, h))).collect();
    let cr: Vec<u64> = tuples_u.iter().map(|t| hash_of::<crc::Crc>(|h| std::hash::Hash::hash(t, h))).collect();
    println!("  (kind, a, b) tuples like the type interner's tmap ({} distinct):", tuples_u.len());
    qline("Fx", &measure(&fx));
    qline("CRC", &measure(&cr));
    println!(
        "    HashMap insert + 2 lookups: Fx {:.1} ns, CRC {:.1} ns per operation",
        map_ns::<base::Fx, (u32, u32, u32)>(&tuples_u),
        map_ns::<crc::Crc, (u32, u32, u32)>(&tuples_u)
    );
    let lists: Vec<Vec<u32>> =
        (0..200_000).map(|_| (0..1 + rnd() % 6).map(|_| (rnd() % 100_000) as u32).collect()).collect();
    for (name, f) in [("Fx list_hash", base::fx_list as fn(&[u32]) -> u64), ("CRC list hash", crc::crc_list)] {
        let t = best(9, || lists.iter().fold(0u64, |a, l| a ^ f(l)));
        let q = measure(&{
            let mut v: Vec<u64> = lists.iter().map(|l| f(l)).collect();
            v.sort_unstable();
            v.dedup();
            v
        });
        println!("  {name:<16} {:.2} ns per list (1-6 elements)", t * 1e9 / lists.len() as f64);
        qline(name, &q);
    }
}
