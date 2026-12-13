//! The CPU's latency and bandwidth over working-set size, on both core types (docs/SILICON.md, unit 5): where the L1,
//! the cluster L2, the system level cache and DRAM begin and end.
//!
//! `cargo run --release -p concorde-silicon --example silicon_cache`

use concorde_cpu::qos::Qos;
use concorde_silicon::cache;

fn main() {
    let only_lat = std::env::args().any(|a| a == "lat");
    let sizes_kib: Vec<usize> = vec![
        64, 96, 192, 512, 1024, 4096, 8192, 12288, 16384, 24576, 32768, 49152, 65536, 98304, 131072, 262144, 1048576,
    ];
    println!("dependent-load latency, ns (minimum of 3 runs of 2M steps): a random cycle over all 128-byte lines, and");
    println!(
        "one that takes the lines of each 16 KiB page in random order before the next page (one TLB miss per 128)"
    );
    println!("{:>10} {:>10} {:>10} {:>12} {:>12}", "set", "Super", "Perf", "Super paged", "Perf paged");
    for &k in &sizes_kib {
        let rings = [cache::chase_ring(k << 10), cache::chase_ring_paged(k << 10)];
        let mut row = vec![];
        for (ring, qos) in [
            (&rings[0], Qos::UserInteractive),
            (&rings[0], Qos::Background),
            (&rings[1], Qos::UserInteractive),
            (&rings[1], Qos::Background),
        ] {
            let r = ring;
            row.push(std::thread::scope(|s| {
                s.spawn(move || {
                    qos.set_current();
                    cache::chase(r, 2_000_000, 3)
                })
                .join()
                .unwrap()
            }));
        }
        println!("{:>8}KB {:>10.2} {:>10.2} {:>12.2} {:>12.2}", k, row[0], row[1], row[2], row[3]);
    }
    if only_lat {
        return;
    }
    println!("\nstreaming read bandwidth, GB/s (each thread sums its share of the set, 8 GB read in all)");
    let cols: [(&str, usize, Qos); 5] = [
        ("1 Super", 1, Qos::UserInteractive),
        ("6 Super", 6, Qos::UserInteractive),
        ("1 Perf", 1, Qos::Background),
        ("12 Perf", 12, Qos::Background),
        ("18 any", 18, Qos::UserInitiated),
    ];
    print!("{:>10}", "set");
    for c in &cols {
        print!(" {:>9}", c.0);
    }
    println!();
    for &k in &sizes_kib {
        print!("{:>8}KB", k);
        for &(_, t, q) in &cols {
            print!(" {:>9.1}", cache::read_bw(k << 10, t, 8 << 30, q));
        }
        println!();
    }
}
